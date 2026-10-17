"""Streamlit interface: dated fixed-camera maize images -> plant heights and growth curves with the released model."""
from __future__ import annotations
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import pandas as pd
import streamlit as st
try:
    from .engine import APP_VERSION, Config, Models, analyse, default_metadata, package
except ImportError:                                   # streamlit runs this file as a script
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
    from engine import APP_VERSION, Config, Models, analyse, default_metadata, package  # type: ignore

HERE = Path(__file__).resolve().parent; EXAMPLES_DIR = HERE/"examples"
EXAMPLES = {}
for d in sorted(EXAMPLES_DIR.glob("*/")) if EXAMPLES_DIR.exists() else []:
    if (d/"example.json").exists():
        spec = json.loads((d/"example.json").read_text()); spec["dir"] = d; EXAMPLES[spec["title"]] = spec

st.set_page_config(page_title="Bayesian Plant Height", page_icon="🌽", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>.block-container {max-width: 1100px; padding-top: 2rem;}
.hero {padding: 1.1rem 1.5rem; border-radius: 16px; background: linear-gradient(120deg,#173d2c,#296347); color: white; margin-bottom: 1.2rem;}
.hero h1 {margin:0; font-size:1.9rem; color:white;} .hero p {margin:.4rem 0 0; color:#e7f3eb; font-size:1.0rem;}</style>
<div class="hero"><h1>Bayesian longitudinal plant height</h1>
<p>Images from a fixed camera, in date order, become a height and a growth curve for every plant in view. Every image updates a distribution over each plant's height; the prior from earlier images guides the analysis of the next one.</p></div>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the pose detector, the plant-pixel classifier and Segment Anything (downloaded once)")
def load_models(): return Models("cpu")

class _Upload:
    def __init__(self, name, payload): self.name = name; self._p = payload
    def getvalue(self): return self._p

def _example(spec):
    d = spec["dir"]; imgs = [_Upload(p.name, p.read_bytes()) for p in sorted((d/"images").iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    dates = _Upload("image_dates.csv", (d/"image_dates.csv").read_bytes()) if (d/"image_dates.csv").exists() else None
    return imgs, dates

def _dates_from_csv(up, base):
    if up is None: return base
    sup = pd.read_csv(BytesIO(up.getvalue())); sup = sup.rename(columns={c: {"image": "filename", "file": "filename", "date": "capture_datetime", "datetime": "capture_datetime", "camera": "camera_id", "plot": "camera_id"}.get(c.strip().lower(), c) for c in sup.columns})
    if not {"filename", "capture_datetime"}.issubset(sup.columns): raise ValueError("The date table needs the columns filename and capture_datetime (and, optionally, camera_id).")
    if "camera_id" not in sup: sup["camera_id"] = "camera_1"
    sup["filename"] = sup.filename.map(lambda s: Path(str(s)).name)
    m = base[["filename"]].merge(sup[["filename", "capture_datetime", "camera_id"]], on="filename", how="left")
    m["camera_id"] = m.camera_id.fillna("camera_1"); m["capture_datetime"] = m.capture_datetime.fillna(""); return m

def _show(payload):
    res = payload["results"]; H = res.heights
    st.divider()
    for w in res.warnings: st.warning(w)
    if H is None or len(H) == 0:
        st.error("No plant was tracked. Check the dates and that the images come from a fixed camera."); return
    fr = H[H.front_row]; cams = sorted(H.camera_id.astype(str).unique())
    cam = st.selectbox("Camera", cams) if len(cams) > 1 else cams[0]
    F = fr[fr.camera_id.astype(str) == cam]; P = res.plots.get(cam, {})
    st.subheader(f"Heights: {F.plant_id.nunique()} plants in {F.filename.nunique()} images")
    if "all" in P: st.image(P["all"], caption="Height by day for every plant in the front row, with its 90% interval.", width="stretch")
    single = sorted(k for k in P if k != "all")
    if single:
        with st.expander(f"Each plant on its own ({len(single)} growth curves)", expanded=False):
            for i in range(0, len(single), 3):
                for col, pid in zip(st.columns(3), single[i:i+3]): col.image(P[pid], caption=f"plant {pid}", width="stretch")
    cols = ["plant_id", "date", "days_after_first_image", "height_cm", "height_90_low_cm", "height_90_high_cm", "growth_cm_day", "filename"]
    show = F[[c for c in cols if c in F]].copy(); num = show.select_dtypes("number").columns; show[num] = show[num].round(1)
    st.dataframe(show, width="stretch", hide_index=True)
    a, b, c = st.columns(3)
    a.download_button("Download the height table (CSV)", H.to_csv(index=False).encode(), "height_estimates.csv", "text/csv", width="stretch")
    if "all" in P: b.download_button("Download the growth curves (PNG)", P["all"], f"{cam}_growth_curves.png", "image/png", width="stretch")
    c.download_button("Download everything (ZIP)", payload["zip"], "plant_height_results.zip", "application/zip", width="stretch")

src = st.radio("Images", ["Upload my images", "Try an included example"], horizontal=True, label_visibility="collapsed")
preset_scale = None
if src == "Try an included example":
    if not EXAMPLES: st.error("No examples are installed."); uploads, dates_up = [], None
    else:
        name = st.selectbox("Example", list(EXAMPLES)); spec = EXAMPLES[name]; uploads, dates_up = _example(spec)
        preset_scale = float(spec["cm_per_px"]); st.caption(spec["description"])
else:
    uploads = st.file_uploader("Images from one fixed camera (JPG or PNG); dates are read from YYYY-MM-DD in the filenames", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"], accept_multiple_files=True)
    dates_up = st.file_uploader("Optional: a date table (CSV with columns filename, capture_datetime and, for several cameras, camera_id)", type=["csv"])
if uploads:
    names = [Path(u.name).name for u in uploads]
    if len(names) != len(set(names)): st.error("Image filenames must be unique."); st.stop()
    payload = {n: u.getvalue() for n, u in zip(names, uploads)}
    sig = sha256(b"|".join(n.encode()+sha256(payload[n]).digest() for n in sorted(names))).hexdigest()
    base = default_metadata(names)
    try: meta = _dates_from_csv(dates_up, base)
    except Exception as e: st.error(str(e)); meta = base
    missing = int((meta.capture_datetime.astype(str).str.strip() == "").sum())
    if missing:
        st.warning(f"{missing} of {len(meta)} images have no date. Enter them below (YYYY-MM-DD) or upload a date table.")
        meta = st.data_editor(meta, hide_index=True, width="stretch", num_rows="fixed", disabled=["filename"], key="meta_"+sig[:12],
                              column_config={"filename": st.column_config.TextColumn("Image"), "capture_datetime": st.column_config.TextColumn("Date", help="2026-07-18"), "camera_id": st.column_config.TextColumn("Camera")})
    left, right = st.columns([1, 2])
    cm_per_px = left.number_input("Centimetres per pixel (vertical, at the plants)", min_value=1e-6, value=preset_scale or 0.344881, format="%.6f",
                                  help="The two installations of the study: 8.5 ft camera-to-row 0.344881; 10.25 ft 0.415886.")
    run = right.button("Run", type="primary", width="stretch")
    if run:
        bar = st.progress(0, text="Loading models")
        def prog(stage, i, n, m): bar.progress(min(0.98, (0.0 if stage == "prepare" else 0.6)+(0.6 if stage == "prepare" else 0.38)*i/max(n, 1)), text=m)
        try:
            models = load_models()
            res = analyse(models, payload, meta, Config(cm_per_px=float(cm_per_px)), progress=prog)
            bar.progress(1.0, text="Done"); st.session_state["payload"] = {"results": res, "zip": package(res)}
        except (RuntimeError, FileNotFoundError) as e:
            bar.empty(); st.error(str(e))
        except Exception as e:
            bar.empty(); st.exception(e)
if "payload" in st.session_state: _show(st.session_state["payload"])
st.caption(f"Bayesian Plant Height {APP_VERSION}. The released model of the manuscript; images are processed on this computer only.")
