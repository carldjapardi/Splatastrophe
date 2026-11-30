from pathlib import Path
import io, json, zipfile
import numpy as np
from PIL import Image

OUT = Path("/tmp/street-towers")
ROOT = Path(__file__).resolve().parents[3]


def get(name):
    source = json.loads(Path(__file__).with_name(name + ".json").read_text())
    return ROOT / "web/public/models" / source["source_asset"]


def decode(path):
    archive = zipfile.ZipFile(path)
    meta = json.loads(archive.read("meta.json"))
    n = meta["count"]

    def im(name):
        return np.array(Image.open(io.BytesIO(archive.read(name))))

    def arr(name):
        a = im(name)
        return a.reshape(-1, a.shape[-1])[:n, :3]

    low, high = [arr(s).astype(float) for s in meta["means"]["files"]]
    lo, hi = np.array(meta["means"]["mins"]), np.array(meta["means"]["maxs"])
    p = lo + (hi - lo) * (low + 256 * high) / 65535
    p = np.sign(p) * np.expm1(abs(p))
    raw = im("sh0.webp")
    tab = np.array(meta["sh0"]["codebook"]) * 0.28209479177387814 + 0.5
    ids = raw.reshape(-1, 4)[:n, :3]
    rgb = tab[ids]
    return archive, p, raw, ids, rgb, tab
