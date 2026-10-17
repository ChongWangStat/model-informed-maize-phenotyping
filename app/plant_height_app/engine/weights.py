"""Model weights used by the application, where they live and how they are fetched.

  maize_pose_2021_best.pt   YOLOv8-pose top/root detector (ours, shipped with the application)
  sam_vit_b_01ec64.pth      Segment Anything ViT-B (Meta AI, Apache-2.0), downloaded on first use
  PlantMod2.hdf5            KAT4IA plant-pixel classifier of Guo et al. (2021), downloaded on first use from the
                            authors' public repository; read with h5py and evaluated in numpy (no TensorFlow needed)
Every file is verified against its SHA-256 before it is used."""
from __future__ import annotations
import hashlib, os, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("PLANT_HEIGHT_MODELS", ROOT / "models"))
FILES = {
    "pose": dict(name="maize_pose_2021_best.pt", sha256="9e25ad4e7490ebc1c951e1e56d6667c4939a9db8d402d365bb7db3c473103b18", url=None),
    "sam": dict(name="sam_vit_b_01ec64.pth", sha256="ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
                url="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"),
    "kat4ia": dict(name="PlantMod2.hdf5", sha256="5ea45013329ffe46cd8292e3153b160c0256085bbb1f7962dc89518af6623b56",
                   url="https://github.com/xingcheg/Plant-Traits-Extraction/raw/master/PlantMod2.hdf5"),
}

def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def path_of(key: str) -> Path: return MODEL_DIR / FILES[key]["name"]

def ensure(key: str, progress=None) -> Path:
    """Return the verified local path of a weight file, downloading it first when it is missing."""
    spec = FILES[key]; p = path_of(key); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if p.exists() and sha256_of(p) == spec["sha256"]: return p
    if spec["url"] is None: raise FileNotFoundError(f"{p} is missing or corrupt and cannot be downloaded; reinstall the application.")
    tmp = p.with_suffix(p.suffix + ".part")
    def hook(n, bs, total):
        if progress and total > 0: progress(f"downloading {spec['name']}", min(n*bs, total), total)
    print(f"downloading {spec['name']} from {spec['url']}", file=sys.stderr, flush=True)
    try: urllib.request.urlretrieve(spec["url"], tmp, reporthook=hook)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {spec['name']} ({e}). Some networks block this address. Download the file in a browser "
                           f"from {spec['url']} , save it as {p} , and start the application again.") from None
    got = sha256_of(tmp)
    if got != spec["sha256"]:
        tmp.unlink(missing_ok=True); raise RuntimeError(f"{spec['name']}: checksum {got} does not match the expected {spec['sha256']}")
    tmp.replace(p); return p

def ensure_all(progress=None) -> dict:
    return {k: ensure(k, progress) for k in FILES}
