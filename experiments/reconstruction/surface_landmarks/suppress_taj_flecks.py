"""Suppress upper Taj splats contradicted by spatially separated training silhouettes."""

import argparse, json, io, zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def decode(src):
    with zipfile.ZipFile(src) as archive:
        metadata = json.loads(archive.read("meta.json"))
        bounds = metadata["means"]
        low, high = [
            np.asarray(Image.open(io.BytesIO(archive.read(name))))
            .reshape(-1, 4)[: metadata["count"], :3]
            .astype("float32")
            for name in bounds["files"]
        ]
    unit = (low + 256 * high) / 65535
    signed = unit * (np.array(bounds["maxs"]) - bounds["mins"]) + bounds["mins"]
    return np.sign(signed) * np.expm1(abs(signed))


def clean(src, cameras, dest, orbit, renders):
    xyz = decode(src).astype("f")
    towers = [(-1.115, -1.267), (-1.125, 1.051), (1.152, 1.009), (1.153, -1.176)]
    upper = xyz[:, 2] > 0.99
    for x, y in towers:
        dist = np.hypot(xyz[:, 0] - x, xyz[:, 1] - y)
        upper |= (dist < 0.25) & (xyz[:, 2] > 0.42)
        # Keep the continuous core of the tapered shaft and spire.
        upper &= ~((dist < 0.024) & (xyz[:, 2] > 0.42))
    upper &= ~(
        (np.hypot(xyz[:, 0] - 0.017, xyz[:, 1] + 0.083) < 0.030) & (xyz[:, 2] > 1.48)
    )
    indices = np.flatnonzero(upper)
    pts = xyz[indices]
    votes = np.zeros((8, len(pts)), dtype="uint8")
    for f in json.loads((cameras / "transforms.json").read_text())["frames"]:
        stem = Path(f["file_path"]).stem.split("_")
        if stem[0] != "train":
            continue
        pose = np.asarray(f["transform_matrix"], dtype="f")
        cam = pose[:3, 3]
        sector = (
            int(np.floor((np.arctan2(cam[1], cam[0]) + np.pi / 8) / (np.pi / 4))) % 8
        )
        v = (pts - cam) @ pose[:3, :3]
        u = -v[:, 0] / v[:, 2]
        w = v[:, 1] / v[:, 2]
        r2 = u * u + w * w
        radial = (
            1 + f.get("k1", 0) * r2 + f.get("k2", 0) * r2**2 + f.get("k3", 0) * r2**3
        )
        x = np.rint(f["fl_x"] * u * radial + f["cx"]).astype(int)
        y = np.rint(f["fl_y"] * w * radial + f["cy"]).astype(int)
        m = np.asarray(Image.open(cameras / f["mask_path"]).convert("L"))
        h, width = m.shape
        ok = (v[:, 2] < 0) & (x >= 2) & (x < width - 2) & (y >= 2) & (y < h - 2)
        # A 5px margin at 1280-wide resolution protects mask and calibration edges.
        d = cv2.distanceTransform((m == 0).astype("uint8"), cv2.DIST_L2, 5)
        ix = np.flatnonzero(ok)
        votes[sector, ix] += d[y[ix], x[ix]] > max(3.0, width / 256)
    # Require corroboration in two distinct sectors, including at least two
    # agreeing photos in each. Keep the central ornament/spire cores protected.
    keepout = ((votes >= 2).sum(axis=0) >= 2) & (votes.sum(axis=0) >= 7)
    # Keep splats overlapping the bright core of the observed front silhouette.
    # The baseline camera is synthetic. The 21 evaluation photos are reserved.
    ids0 = indices[keepout]
    frames = json.loads((orbit / "transforms.json").read_text())["frames"]
    f = next(frame for frame in frames if Path(frame["file_path"]).stem == "eval_00")
    rgb = np.asarray(Image.open(renders / "eval-render-00000.png").convert("RGB"))
    bright = (rgb.max(2) > 75).astype("uint8")
    solid = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    band = cv2.distanceTransform((solid == 0).astype("uint8"), cv2.DIST_L2, 5)
    pose = np.array(f["transform_matrix"])
    q = (xyz[ids0] - pose[:3, 3]) @ pose[:3, :3]
    x = np.rint(-f["fl_x"] * q[:, 0] / q[:, 2] + f["cx"]).astype(int)
    y = np.rint(f["fl_y"] * q[:, 1] / q[:, 2] + f["cy"]).astype(int)
    inside = (x >= 0) & (x < rgb.shape[1]) & (y >= 0) & (y < rgb.shape[0])
    separated = np.zeros(len(ids0), bool)
    separated[inside] = band[y[inside], x[inside]] >= 1.9
    dead = ids0[separated]
    with zipfile.ZipFile(src) as old, zipfile.ZipFile(dest, "w") as new:
        name = json.loads(old.read("meta.json"))["sh0"]["files"][0]
        for info in old.infolist():
            b = old.read(info)
            if info.filename == name:
                im = np.array(Image.open(io.BytesIO(b)).convert("RGBA"))
                im.reshape(-1, 4)[dead, 3] = 0
                buf = io.BytesIO()
                Image.fromarray(im).save(buf, format="WEBP", lossless=True, exact=True)
                b = buf.getvalue()
            new.writestr(info, b)
    print(
        json.dumps(
            dict(
                total=len(xyz),
                tested=len(indices),
                suppressed=len(dead),
                summit=int((xyz[dead, 2] > 1.48).sum()),
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("cameras", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("orbit", type=Path)
    p.add_argument("renders", type=Path)
    clean(**vars(p.parse_args()))
