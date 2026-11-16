"""Live record-date experiments for the revision. The released filter (code/final_filter_v9.py) is loaded from its source with three
named hooks (all off by default, so the default run is the released model) and a disk cache of the SAM image embeddings.
  hooks: init_lo/init_hi (range of the first-image height prior), tops (replace the segmentation candidates of an image),
         eps2/s_out2 (the second component of Eq. 3 only).
Usage: python3 rev_filter.py [tag ...]   (no tag = every experiment not yet done)"""
from common import *
import numpy as np, pandas as pd, torch, types, sys, time, json
torch.set_num_threads(int(os.environ.get("REV_THREADS", "1")))
import final_filter as ff, final_filter_v9 as f9
from final_filter_v5 import Data2024, Data2021, to_frame
from run_final import FINAL

src = (PKG/"code"/"final_filter_v9.py").read_text().split('if __name__ == "__main__":')[0]
REP = [("h = rng.uniform(hj0.min()-20, hj0.max()+60, N); g = rng.normal(g0[0], g0[1], N)\n                    s = np.exp(rng.normal(np.log(s0), s_logsd, N))\n                else:",
        "h = rng.uniform(hj0.min()-HOOK['init_lo'], hj0.max()+HOOK['init_hi'], N); g = rng.normal(g0[0], g0[1], N)\n                    s = np.exp(rng.normal(np.log(s0), s_logsd, N))\n                else:"),
       ("                tops = [tp-c for tp in tops]\n",
        "                if HOOK['tops'] is not None: tops = HOOK['tops'](cam, t, u, tops, float(np.min(y1))+c, first)\n                tops = [tp-c for tp in tops]\n"),
       ("if used: ll = ll+loglik_located_mix(h, [yg-tops[k] for k in keep], sig_e, eps, s_out)",
        "if used: ll = ll+loglik_located_mix(h, [yg-tops[k] for k in keep], sig_e, eps if HOOK['eps2'] is None else HOOK['eps2'], s_out if HOOK['s_out2'] is None else HOOK['s_out2'])")]
for a, b in REP:
    assert src.count(a) == 1, a[:60]; src = src.replace(a, b)
HOOK0 = dict(init_lo=20, init_hi=60, tops=None, eps2=None, s_out2=None); HOOK = dict(HOOK0)
M = types.ModuleType("rev_v9"); M.__dict__["HOOK"] = HOOK; exec(compile(src, "rev_v9", "exec"), M.__dict__)

EMB = CACHE/"emb"; EMB.mkdir(parents=True, exist_ok=True); _MEM = {}
def set_image_disk(key, im):
    f = EMB/(str(key).replace("/", "_")+".pt")
    if key not in _MEM:
        if f.exists(): _MEM[key] = torch.load(f)
        else:
            ff.pred.set_image(im); _MEM[key] = (ff.pred.features, ff.pred.original_size, ff.pred.input_size); torch.save(_MEM[key], f)
    feat, osz, isz = _MEM[key]; ff.pred.features = feat; ff.pred.original_size = osz; ff.pred.input_size = isz; ff.pred.is_image_set = True
M.set_image_cached = set_image_disk

class Wrap:
    """the data adapter with: a confidence threshold on the detector's proposals, no plant-pixel mask, one image-date dropped per camera"""
    def __init__(self, D, conf=None, nomask=False, drop=None):
        self.D, self.conf, self.nomask, self.drop = D, conf, nomask, drop
        self.dates = {c: sorted(g.date.unique()) for c, g in D.rec.groupby("cam")}
    def __getattr__(self, k): return getattr(self.D, k)
    def jth(self, cam, t, j): d = self.dates[cam]; return j is not None and j <= len(d) and pd.Timestamp(t) == pd.Timestamp(d[j-1])
    def proposals(self, cam, t):
        if self.jth(cam, t, self.drop): return np.zeros((0, 4))
        P = self.D.proposals(cam, t)
        return P[P[:, 3] >= self.conf] if self.conf else P
    def image(self, cam, t, here):
        img, im, m = self.D.image(cam, t, here)
        return img, im, (np.ones_like(m) if self.nomask else m)

def inject(W, j, cm):
    """at the j-th image-date of every camera, every plant's segmentation candidates are replaced by one wrong candidate `cm` above its tallest box top"""
    def f(cam, t, u, tops, box_top_row, first): return [box_top_row-cm/W.scale] if W.jth(cam, t, j) else tops
    return f

EXP = {  # tag: (wrapper options, run() options as multipliers or values, hooks)
 "base": ({}, {}, {}),
 "nomask": (dict(nomask=True), {}, {}),
 "eq3_single": ({}, {}, dict(eps2=0.0)),
 "eq3_wide": ({}, {}, dict(s_out2=75.0)),
 "inject1": ({}, {}, dict(inject=(1, 30.0))), "inject2": ({}, {}, dict(inject=(2, 30.0))), "inject3": ({}, {}, dict(inject=(3, 30.0))),
 "drop2": (dict(drop=2), {}, {}), "drop3": (dict(drop=3), {}, {}), "drop4": (dict(drop=4), {}, {}),
 "conf10": (dict(conf=0.10), {}, {}), "conf25": (dict(conf=0.25), {}, {}),
 "sige12": ({}, dict(sig_e=12.5), {}), "sige50": ({}, dict(sig_e=50.0), {}),
 "qh2": ({}, dict(qh=2.0), {}), "qh8": ({}, dict(qh=8.0), {}),
 "qg05": ({}, dict(qg=0.5), {}), "qg2": ({}, dict(qg=2.0), {}),
 "g0_2": ({}, dict(g0cm=(2.0, 2.0)), {}), "g0_6": ({}, dict(g0cm=(6.0, 2.0)), {}),
 "init_wide": ({}, {}, dict(init_lo=40, init_hi=120)),
}
def one(tag, year):
    f = OUT/"live"/f"{tag}_{year}.csv"
    if f.exists(): return
    wopt, ropt, hopt = EXP[tag]; D = Data2024() if year == 2024 else Data2021(); W = Wrap(D, **wopt)
    HOOK.clear(); HOOK.update(HOOK0); h = dict(hopt)
    if "inject" in h: j, cm = h.pop("inject"); HOOK["tops"] = inject(W, j, cm)
    HOOK.update(h)
    r = dict(ropt); g0cm = r.pop("g0cm", (4.0, 2.0)); t0 = time.time()
    L = M.run(W, g0=(g0cm[0]/D.scale, g0cm[1]/D.scale), maskdir=None, verbose=False, **{**FINAL, **r})
    F = to_frame({k: {kk: vv for kk, vv in v.items() if kk not in ("track", "comp", "prompts", "labels", "cand_ext")} for k, v in L.items()}, D, "L_")
    F.to_csv(f, index=False); e = (F.L_h_cm-F.manual).dropna()
    print(f"{tag} {year}: n {len(e)} bias {e.mean():+.2f} rmse {np.sqrt((e**2).mean()):.2f}  {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    tags = sys.argv[1:] or list(EXP)
    for tag in tags:
        for year in (2024, 2021): one(tag, year)
