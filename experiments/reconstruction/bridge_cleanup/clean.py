"""Remove unsupported raw returns around the surveyed bridge framing in a SOG v2."""

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def repair(source, target):
    with zipfile.ZipFile(source) as archive:
        meta = json.loads(archive.read("meta.json"))
        count = meta["count"]

        def pixels(name):
            return np.asarray(Image.open(io.BytesIO(archive.read(name))))

        def rows(name):
            image = pixels(name)
            return image.reshape(-1, image.shape[-1])[:count]

        lower, upper = (rows(n)[:, :3].astype(float) for n in meta["means"]["files"])
        lo, hi = np.array(meta["means"]["mins"]), np.array(meta["means"]["maxs"])
        means = lo + (hi - lo) * (lower + 256 * upper) / 65535
        xyz = 2000 * np.sign(means) * np.expm1(abs(means))
        x, y, z = xyz.T
        scale_name = meta["scales"]["files"][0]
        table = np.array(meta["scales"]["codebook"])
        scales = rows(scale_name)[:, :3]
        radius = 2000 * np.exp(table[scales[:, 0]])
        raw = abs(radius - 0.92) < 0.005
        deck = (abs(y - 0.06) < 0.02) & (abs(radius - 0.52) < 0.005)
        centers = xyz[deck]
        centers = centers[np.argsort(centers[:, 0])]
        deck_delta = z - np.interp(x, centers[:, 0], centers[:, 2])
        # Construction layers have distinct footprints. Protect every complete
        # hanger, cable, chord, diagonal and the entire west photo-transfer ROI.
        framing = (~raw) & (abs(abs(y) - 13.25) < 0.025) & (abs(x) < 989)
        eligible = raw & (abs(x) >= 597.9) & (abs(x) < 988) & (deck_delta > 0.62)
        # Full measured tower envelope includes horizontal portals and saddles.
        tower = (abs(abs(x) - 625.1) < 8.5) & (abs(y) < 19.2)
        eligible &= ~tower
        idx = np.flatnonzero(eligible)
        nearest = cKDTree(xyz[framing]).query(xyz[idx], workers=2)[0]
        keep = np.ones(count, bool)
        keep[idx[nearest > 1.0]] = False
        trim = np.zeros(count, bool)
        trim[idx[nearest <= 1.0]] = True
        meta["count"] = int(keep.sum())
        # Keep exact pre-existing codewords and atlas width. No spatial or
        # color quantization is repeated, including on the west truss.
        with zipfile.ZipFile(target, "w") as dest:
            for member in archive.infolist():
                if member.filename == "meta.json":
                    payload = json.dumps(meta, separators=(",", ":")).encode()
                else:
                    image = pixels(member.filename)
                    h, w, c = image.shape
                    flat = image.reshape(-1, c)[:count].copy()
                    if member.filename == scale_name:
                        wanted = table[flat[trim, :3]] + np.log(0.43 / 0.92)
                        flat[trim, :3] = np.abs(wanted[:, :, None] - table).argmin(
                            axis=-1
                        )
                    h_out = int(np.ceil(meta["count"] / (4 * w))) * 4
                    out = np.zeros((h_out, w, c), np.uint8)
                    out.reshape(-1, c)[: meta["count"]] = flat[keep]
                    buf = io.BytesIO()
                    Image.fromarray(out).save(
                        buf, format="WEBP", lossless=True, exact=True, method=4
                    )
                    payload = buf.getvalue()
                dest.writestr(copy.copy(member), payload)
    return dict(
        before=count,
        after=meta["count"],
        removed=int((~keep).sum()),
        narrowed=int(trim.sum()),
        preserved_modeled_samples=int((~raw).sum()),
        protected_tower_samples=int(tower.sum()),
        removed_maximum_distance_m=float(nearest.max()),
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("source", type=Path)
    arg.add_argument("target", type=Path)
    a = arg.parse_args()
    print(json.dumps(repair(a.source, a.target), indent=2))
