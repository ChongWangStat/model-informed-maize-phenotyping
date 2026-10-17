"""From dated images to plant heights: proposals (YOLOv8-pose, TTA) -> plant-pixel mask (KAT4IA weights, numpy) ->
the frozen Bayesian longitudinal model (SAM-prompted extents, particle filter) -> tables, annotated images, a growth curve per plant.

Frames are analysed at the working size of the released model (longer side 1030 px, the stored size of the study's
photographs); the centimetre-per-pixel scale the user supplies for the original image is rescaled accordingly."""
from __future__ import annotations
import gc, io, json, re, zipfile, hashlib
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from . import weights
from .proposals import load_detector, tta_proposals
from .plantmask import load_mlp, plant_mask
from .segmenter import Segmenter
from .model import run_series, to_cm, FINAL, REFERENCE

APP_VERSION = "2.2.0"
WORK_LONG_SIDE = 1030
CALIBRATIONS = {"2021 installation (10.25 ft, 0.415886 cm/px)": 0.415886, "2024 installation (8.5 ft, 0.344881 cm/px)": 0.344881}

@dataclass
class Config:
    cm_per_px: float = 0.344881                   # for the ORIGINAL image
    expected_plants_by_camera: dict = field(default_factory=dict)
    numbering: str = "left_to_right"
    particles: int = FINAL["N"]
    device: str = "cpu"
    keep_masks: bool = True
    annotate: bool = True                          # False frees each frame once it is filtered (long batch runs)

@dataclass
class Results:
    heights: pd.DataFrame
    tracks: pd.DataFrame
    images: pd.DataFrame
    annotated: dict                                # name -> PNG bytes
    plots: dict                                    # camera -> {"all": PNG of every plant, plant_id: PNG} 
    warnings: list
    config: dict

class Models:
    """Loaded once per process."""
    def __init__(self, device="cpu", progress=None):
        paths = weights.ensure_all(progress)
        self.detector = load_detector(paths["pose"]); self.mlp = load_mlp(paths["kat4ia"]); self.seg = Segmenter(paths["sam"], device); self.device = device

DATE_RE = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")
def date_from_name(name: str):
    m = DATE_RE.search(Path(name).name)
    if not m: return None
    try: return pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError: return None

def default_metadata(names, payload=None) -> pd.DataFrame:
    rows = []
    for n in names:
        d = date_from_name(n); rows.append(dict(filename=Path(n).name, capture_datetime=d.strftime("%Y-%m-%d") if d is not None else "", camera_id="camera_1"))
    return pd.DataFrame(rows)

def _working_frame(path_or_bytes):
    im = Image.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes).convert("RGB")
    W0, H0 = im.size; f = WORK_LONG_SIDE/max(W0, H0)
    if abs(f-1) > 1e-6: im = im.resize((int(round(W0*f)), int(round(H0*f))), Image.BILINEAR)
    return im, f

def _cache_key(im: Image.Image) -> str: return hashlib.sha256(np.asarray(im).tobytes()).hexdigest()[:16]

def prepare_frame(models: Models, name, source, cache_dir: Path | None = None):
    """proposals and plant-pixel mask of one image at the working size; cached on disk by content hash when cache_dir is given."""
    im, f = _working_frame(source); arr = np.asarray(im); key = _cache_key(im)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True); pf, mf = cache_dir/f"{key}_proposals.npy", cache_dir/f"{key}_mask.png"
        if pf.exists() and mf.exists():
            return dict(name=name, image=arr, proposals=np.load(pf), plant_mask=np.asarray(Image.open(mf).convert("L")) > 127, resize=f)
    prop = tta_proposals(models.detector, im, models.device); mask = plant_mask(arr, models.mlp)
    if cache_dir is not None: np.save(pf, prop); Image.fromarray((mask*255).astype(np.uint8)).save(mf)
    return dict(name=name, image=arr, proposals=prop, plant_mask=mask, resize=f)

def _front_row(F: pd.DataFrame, tracks: dict, K: int, numbering: str):
    """Which tracked plants to number and plot: those the camera sees throughout (present in at least half its images)
    and standing in the row nearest the camera (ground row not far above the others). Every such plant is numbered,
    left to right at first sight; the expected count only decides whether a warning is issued, because a camera
    usually sees a plant or two beyond the ones the user has in mind, and dropping the extras by persistence would
    sometimes drop a short plant instead of a background one."""
    n_img = F["name"].nunique() if "name" in F else F.filename.nunique()
    T = F.groupby("track").agg(ground=("ground_row_px", "median"), n=("h_px", "size"), x=("x_px", "first"))
    if len(T) == 0: return {}
    stable = T[T.n >= max(2, 0.5*n_img)]
    if stable.empty: stable = T.sort_values("n", ascending=False).iloc[:max(1, K)]
    front = stable[stable.ground >= stable.ground.median()-60]          # a background-row plant sits well higher in the frame
    if front.empty: front = stable
    order = front.sort_values("x", ascending=(numbering == "left_to_right"))
    return {u: i+1 for i, u in enumerate(order.index)}

def analyse(models: Models, images: dict, metadata: pd.DataFrame, config: Config, progress=None, cache_dir: Path | None = None) -> Results:
    """images: filename -> path or bytes. metadata: filename, capture_datetime, camera_id."""
    meta = metadata.copy(); meta["filename"] = meta.filename.map(lambda s: Path(str(s)).name)
    meta["date"] = pd.to_datetime(meta.capture_datetime.astype(str).str.strip(), errors="coerce").dt.normalize()
    warnings = []
    bad = meta[meta.date.isna()]
    if len(bad): warnings.append("Images without a readable date were skipped: "+", ".join(bad.filename)); meta = meta[meta.date.notna()]
    all_rows, img_rows, annotated, plots, track_rows = [], [], {}, {}, []
    cams = sorted(meta.camera_id.astype(str).unique()); total = len(meta); done = 0
    for cam in cams:
        sub = meta[meta.camera_id.astype(str) == cam].sort_values(["date", "filename"])
        dup = sub[sub.date.duplicated(keep="first")]
        if len(dup): warnings.append(f"{cam}: more than one image on a date; the first by filename was used, skipped: "+", ".join(dup.filename)); sub = sub[~sub.date.duplicated(keep="first")]
        frames = []
        for _, r in sub.iterrows():
            if progress: progress("prepare", done, total, f"{cam}: detecting plants in {r.filename}")
            fr = prepare_frame(models, r.filename, images[r.filename], cache_dir); fr["date"] = r.date; frames.append(fr); done += 1
            img_rows.append(dict(camera_id=cam, filename=r.filename, date=r.date.date(), proposals=len(fr["proposals"]), plant_pixel_fraction=float(fr["plant_mask"].mean()), resize_factor=fr["resize"]))
        if not frames: continue
        f = frames[0]["resize"]; scale = config.cm_per_px/f
        def prog(i, n, m):
            if progress: progress("filter", i, n, f"{cam}: {m}")
        rows, tracks = run_series(frames, models.seg, scale, progress=prog, keep_masks=config.keep_masks and config.annotate, release=not config.annotate, N=int(config.particles))
        if not rows: warnings.append(f"{cam}: no plant was detected in any image"); continue
        F = to_cm(rows, scale); F["camera_id"] = cam
        K = config.expected_plants_by_camera.get(cam); ids = _front_row(F, tracks, int(K) if K else 6, config.numbering)
        F["plant_id"] = F.track.map(ids); F["front_row"] = F.plant_id.notna()
        n_front = F[F.front_row].track.nunique()
        if K is not None and n_front != int(K): warnings.append(f"{cam}: {n_front} plants numbered where {K} were expected. The camera may see plants beyond the ones you counted, or a plant may be missing; check the annotated images. Every tracked plant is in the table either way.")
        t0 = F.date.min(); F["days_after_first_image"] = (F.date-t0).dt.days
        F["status"] = np.where(F.n_kept > 0, "boxes and mask", "boxes only")
        all_rows.append(F)
        for u, tr in tracks.items(): track_rows.append(dict(camera_id=cam, track=u, plant_id=ids.get(u), first_seen=tr["first_date"].date(), images_seen=tr["n"], x_first_px=tr["x_first"]))
        if config.annotate: annotated.update(_annotate(frames, F, scale))
        plots[cam] = _plots(F, cam); frames = None; gc.collect()
    heights = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    if len(heights):
        heights["date"] = heights.date.dt.date
        cols = ["camera_id", "plant_id", "track", "front_row", "filename", "date", "days_after_first_image", "h_cm", "r05_cm", "r95_cm", "r_sd_cm", "g_cm_day", "g_sd_cm_day", "first", "status",
                "box_top_cm", "extent_cm", "n_proposals", "n_candidates", "n_kept", "both_prompts", "x_px", "ground_row_px", "cam_offset_px", "pan_px", "reg_snr"]
        heights = heights.rename(columns={"name": "filename"})[cols].rename(columns={"h_cm": "height_cm", "r05_cm": "height_90_low_cm", "r95_cm": "height_90_high_cm", "r_sd_cm": "height_sd_cm", "g_cm_day": "growth_cm_day", "g_sd_cm_day": "growth_sd_cm_day", "first": "first_sighting"})
        heights = heights.sort_values(["camera_id", "front_row", "plant_id", "date"], ascending=[True, False, True, True]).reset_index(drop=True)
    cfg = asdict(config); cfg["model"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in FINAL.items()}; cfg["model"]["N"] = int(config.particles); cfg["app_version"] = APP_VERSION; cfg["reference_interval"] = dict(REFERENCE)
    return Results(heights, pd.DataFrame(track_rows), pd.DataFrame(img_rows), annotated, plots, warnings, cfg)

# ----------------------------------------------------------------------------------------------------- outputs
def _font(size=16):
    try: return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception: return ImageFont.load_default()

def _annotate(frames, F, scale):
    out = {}; font = _font(15)
    for fr in frames:
        im = Image.fromarray(fr["image"]).convert("RGBA"); ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
        rows = F[F["name"] == fr["name"]]
        for _, r in rows.iterrows():
            col = (50, 115, 196, 255) if r.front_row else (150, 150, 150, 255)
            if isinstance(r.get("mask", None), np.ndarray) and r.front_row:
                m = Image.fromarray((r["mask"]*90).astype(np.uint8)); tint = Image.new("RGBA", im.size, (255, 102, 204, 0)); tint.putalpha(m); ov = Image.alpha_composite(ov, tint); dr = ImageDraw.Draw(ov)
            x = r.x_px; yg = r.ground_row_px; yt = yg-r.h_px
            dr.line([(x, yg), (x, yt)], fill=col, width=2); dr.line([(x-14, yt), (x+14, yt)], fill=col, width=3); dr.line([(x-10, yg), (x+10, yg)], fill=col, width=2)
            dr.line([(x, yg-r.r05_px), (x, yg-r.r95_px)], fill=(255, 255, 255, 160), width=6)
            lab = f"{int(r.plant_id)}: {r.h_cm:.0f} cm" if r.front_row else f"{r.h_cm:.0f}"
            dr.text((x+6, yt-18), lab, fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0, 200))
        im = Image.alpha_composite(im, ov).convert("RGB"); b = io.BytesIO(); im.save(b, "PNG", optimize=True); out[fr["name"]] = b.getvalue()
    return out

def _curve(ax, g, t0, show_ylabel=True):
    """one plant's growth curve: posterior mean and the 90% interval for the height"""
    x = (g.date-t0).dt.days.values
    ax.fill_between(x, g.r05_cm.values, g.r95_cm.values, color="#2f6b4f", alpha=0.25, lw=0, zorder=1)
    ax.plot(x, g.h_cm.values, "-o", color="#173d2c", ms=3.5, lw=1.5, zorder=3)
    ax.grid(color="0.92"); ax.set_xlabel("days after first image")
    if show_ylabel: ax.set_ylabel("height, cm")

def _plots(F, cam):
    """One growth curve for every numbered plant: a sheet of all of them, and one figure per plant.
    The photographs themselves are the user's own input and are not redrawn here; the annotated images, which
    carry the tracked stem, ground and tip, are written beside these figures for checking an odd curve."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    G = F[F.front_row].sort_values(["plant_id", "date"]); out = {}
    if not len(G): return out
    t0 = F.date.min()
    groups = [(int(pid), g) for pid, g in G.groupby("plant_id")]
    ylim = (min(0.0, float(G.r05_cm.min())-5), float(G.r95_cm.max())+5)
    xlim = (-0.5, float((G.date.max()-t0).days)+0.5)
    for pid, g in groups:                                            # one figure per plant
        fig, ax = plt.subplots(figsize=(5.6, 3.6)); _curve(ax, g, t0)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_title(f"{cam} · plant {pid}: {g.h_cm.iloc[-1]:.0f} cm on day {(g.date.iloc[-1]-t0).days}", fontsize=10)
        fig.tight_layout(); b = io.BytesIO(); fig.savefig(b, format="png", dpi=150); plt.close(fig); out[pid] = b.getvalue()
    nc = min(3, len(groups)); nr = int(np.ceil(len(groups)/nc))      # and the sheet of all of them
    fig, axes = plt.subplots(nr, nc, figsize=(4.1*nc, 2.9*nr), sharex=True, sharey=True, squeeze=False)
    for ax, (pid, g) in zip(axes.ravel(), groups):
        _curve(ax, g, t0, show_ylabel=False); ax.set_title(f"plant {pid}", fontsize=10); ax.set_xlabel("")
    for ax in axes.ravel()[len(groups):]: ax.axis("off")
    for ax in axes[-1]: ax.set_xlabel("days after first image")
    for r in axes: r[0].set_ylabel("height, cm")
    axes[0][0].set_xlim(*xlim); axes[0][0].set_ylim(*ylim)
    fig.suptitle(f"{cam}: height by day, with its 90% interval", fontsize=11)
    fig.tight_layout(); b = io.BytesIO(); fig.savefig(b, format="png", dpi=150); plt.close(fig); return dict(out, **{"all": b.getvalue()})

def package(results: Results) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("height_estimates.csv", results.heights.to_csv(index=False)); z.writestr("tracks.csv", results.tracks.to_csv(index=False)); z.writestr("images.csv", results.images.to_csv(index=False))
        z.writestr("run_config.json", json.dumps(results.config, indent=1, default=str)); z.writestr("warnings.txt", "\n".join(results.warnings))
        for n, png in results.annotated.items(): z.writestr(f"annotated/{Path(n).stem}.png", png)
        for cam, d in results.plots.items():
            for k, png in d.items(): z.writestr(f"plots/{cam}_{'all_plants' if k == 'all' else f'plant{int(k):02d}'}_growth.png", png)
    return b.getvalue()
