"""Run the measurement-layer model (final_filter_v10) over a few settings, replayed from the recorded numbers,
and score the result: the change in the estimates, the coverage and the proper scores, by year and by period/date.
The settings are chosen from the CAMERA OVERLAP alone; the manual heights only score the outcome."""
import sys, json, itertools, numpy as np, pandas as pd
from scipy import stats
from final_filter_v5 import Data2024, Data2021, to_frame
from final_filter_v10 import run
from run_final import FINAL

from run_replay import load
from paths import DATA
CACHE = {}
def data(year):
    if year not in CACHE:
        D = Data2024() if year == 2024 else Data2021()
        CACHE[year] = (D, load(year))
    return CACHE[year]

def fit(cfg_cm, year):
    D, rep = data(year); cfg = dict(FINAL)
    cfg.update({k: (v/D.scale if k in ("tau_b", "tau_u") else v) for k, v in cfg_cm.items()})
    L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, replay=rep, verbose=False, **cfg)
    return to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_")

def crps(mu, sd, y):
    z = (y-mu)/sd; return float((sd*(z*(2*stats.norm.cdf(z)-1)+2*stats.norm.pdf(z)-1/np.sqrt(np.pi))).mean())
def wis(lo, hi, y, a=.10): return float(((hi-lo)+2/a*(lo-y)*(y < lo)+2/a*(y-hi)*(y > hi)).mean())
def grp(F, year):
    return F.date.map(lambda d: "early" if d.day <= 10 else ("mid" if d.day <= 18 else "late")) if year == 2024 else F.date.dt.strftime("%d %b")

def score(F, year, label):
    ref = pd.read_csv(DATA/f"ours_final_{year}.csv", parse_dates=["date"])[["plant", "date", "manual", "L_h_cm"]].rename(columns={"L_h_cm": "h0"})
    m = ref.merge(F.drop(columns=[c for c in F.columns if c == "manual"]), on=["plant", "date"]); e = m.L_h_cm-m.manual; e0 = m.h0-m.manual
    c = lambda lo, hi: 100*float(((lo <= m.manual) & (m.manual <= hi)).mean())
    out = dict(year=year, label=label, n=len(m), dmax=float((m.L_h_cm-m.h0).abs().max()), dmean=float((m.L_h_cm-m.h0).abs().mean()),
               bias=e.mean(), rmse=np.sqrt((e**2).mean()), mae=e.abs().mean(), bias0=e0.mean(), rmse0=np.sqrt((e0**2).mean()),
               sd=float(np.sqrt((m.L_sd_cm**2).mean())), c50=c(m.L_h_cm-0.6745*m.L_sd_cm, m.L_h_cm+0.6745*m.L_sd_cm),
               c80=c(m.L_q10_cm, m.L_q90_cm), c90=c(m.L_q05_cm, m.L_q95_cm), w90=float((m.L_q95_cm-m.L_q05_cm).mean()),
               crps=crps(m.L_h_cm.values, m.L_sd_cm.values, m.manual.values), wis=wis(m.L_q05_cm.values, m.L_q95_cm.values, m.manual.values))
    m["grp"] = grp(m, year)
    out["by"] = {g: round(100*float(((S.L_q05_cm <= S.manual) & (S.manual <= S.L_q95_cm)).mean())) for g, S in m.groupby("grp", sort=False)}
    return out

CONFIGS = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [
    {}, {"tau_b": 9.7, "tau_u": 4.0}, {"kap_b": 0.072}, {"kap_b": 0.072, "tau_u": 4.0}, {"tau_b": 9.7}, {"tau_u": 10.4}]
print(f"{'setting':<34}{'year':>5}{'|dh|max':>8}{'bias':>7}{'RMSE':>6}{'MAE':>6}{'post sd':>8}{'c50':>5}{'c80':>5}{'c90':>5}{'w90':>6}{'CRPS':>7}{'WIS':>7}  by period")
for cfg in CONFIGS:
    for year in (2024, 2021):
        r = score(fit(cfg, year), year, json.dumps(cfg))
        print(f"{json.dumps(cfg):<34}{year:>5}{r['dmax']:>8.1f}{r['bias']:>7.1f}{r['rmse']:>6.1f}{r['mae']:>6.1f}{r['sd']:>8.1f}"
              f"{r['c50']:>5.0f}{r['c80']:>5.0f}{r['c90']:>5.0f}{r['w90']:>6.1f}{r['crps']:>7.2f}{r['wis']:>7.1f}  {r['by']}")
