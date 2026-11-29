"""Rectify the Hall's actual Japanese national orthophoto onto exposed roof pitches."""

from pathlib import Path
import argparse, json
import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from .nara_roof_photos import DC, sample

# Surveyed-model eave and ridge courses used by complete_elevations.py.
LEVELS = {
    "upper": [
        [0.322, 0.282, 0.232],
        [0.345, 0.252, 0.195],
        [0.375, 0.211, 0.141],
        [0.409, 0.175, 0.084],
        [0.447, 0.131, 0.037],
        [0.472, 0.103, 0.007],
    ],
    "lower": [[0.181, 0.345, 0.309], [0.201, 0.312, 0.276], [0.233, 0.235, 0.177]],
}


def apply(front, baseline, original, photos, output):
    data = PlyData.read(front)["vertex"].data.copy()
    prior = PlyData.read(baseline)["vertex"].data
    no_rear = PlyData.read(original)["vertex"].data
    # Preserve the exact front texture and the earlier north ground-photo patch.
    protected = np.zeros(len(data), bool)
    for k in ["f_dc_0", "f_dc_1", "f_dc_2"]:
        protected |= (data[k] != prior[k]) | (prior[k] != no_rear[k])
    x, y, z = [data[k] for k in "xyz"]
    rgb = np.column_stack([data[f"f_dc_{i}"] for i in range(3)]) * DC + 0.5
    mosaic = np.asarray(Image.open(photos / "gsi-mosaic.jpg").convert("RGB"))
    west = np.asarray(Image.open(photos / "photo3.jpg").convert("RGB"))
    west_mask = np.zeros((586, 850), "uint8")
    # Only unobstructed slates left of the red-leaved tree on this October view.
    cv2.fillPoly(
        west_mask,
        [
            np.array(
                [
                    [267, 246],
                    [308, 222],
                    [346, 203],
                    [354, 204],
                    [355, 230],
                    [351, 247],
                    [355, 267],
                    [266, 274],
                    [260, 267],
                ],
                "int32",
            )
        ],
        1,
    )
    feather = cv2.distanceTransform(west_mask, cv2.DIST_L2, 5)
    changed = np.zeros(len(data), bool)
    counts = {}
    # The 18-level aerial exposure cannot resolve each clay course. Carry actual
    # fine-scale material variation from one continuous crop of this Hall's
    # photographed slate down those faces, without wrapping or synthesizing tiles.
    materials = {}
    for tier, filename, width in [
        ("upper", "photo0.jpg", 850),
        ("lower", "photo7.jpg", 850),
    ]:
        img = np.asarray(Image.open(photos / filename).convert("RGB"), dtype="f") / 255
        gray = img @ np.array([0.2126, 0.7152, 0.0722], dtype="f")
        materials[tier] = (
            gray - cv2.GaussianBlur(gray, (0, 0), img.shape[1] / width * 2.6),
            img.shape[1] / width,
        )

    for name, levels in LEVELS.items():
        L = np.array(levels)
        w = np.interp(z, L[:, 0], L[:, 1])
        d = np.interp(z, L[:, 0], L[:, 2])
        # Use a narrow skin of the known hipped roof; exclude the inter-storey
        # wall, crest, ornamental hips and horizontal undersides.
        dx = abs(abs(x) - w)
        dy = abs(abs(y) - d)
        side = dx < dy
        portion = (
            (z > L[0, 0] + 0.001)
            & (z < L[-1, 0] - 0.002)
            & (np.minimum(dx, dy) < 0.032)
        )
        portion &= (
            (side & (abs(y) < d * 0.985)) | (~side & (y > 0) & (abs(x) < w * 0.985))
        ) & ~protected
        if name == "upper":
            # Upper eave corners at (80,98)..(208,211), central east-west crest
            # at (124,150)..(162,150), in the north-up GSI mosaic.
            hw = np.interp(w, [0.103, 0.282], [18.5, 64])
            depth = np.interp(d, [0.007, 0.232], [0.8, 56.5])
            u = 143.5 + (x / w) * hw
            v = 150.3 - (y / d) * depth
        else:
            # Only the outer belt is visible from above. The upper roof occludes the
            # innermost lower slopes. The eave and shadow boundaries identify both
            # limits of the belt, which supplies the material for each matching face.
            hw = np.interp(w, [0.235, 0.345], [64, 75.5])
            depth = np.interp(d, [0.177, 0.309], [56.5, 70.2])
            u = 143.5 + (x / w) * hw
            v = 155.2 - (y / d) * depth
        ids = np.flatnonzero(portion)
        photo = sample(mosaic, u[ids], v[ids]) / 255.0
        # Compensate for deep west-facing shade and clipped highlights on the east
        # in this aerial exposure. Retain native variations in each photographed face.
        codes = np.where(side[ids], np.where(x[ids] < 0, "west", "east"), "north")
        for face, level in [("west", 0.44), ("east", 0.54), ("north", 0.44)]:
            g = codes == face
            if not np.any(g):
                continue
            values = photo[g]
            med = np.median(values, axis=0)
            photo[g] = np.clip(level + (values - med) * 1.15, 0, 1)
        relief, scale = materials[name]
        travel = np.where(side[ids], y[ids], x[ids])
        if name == "upper":
            sx = 424 + travel / 0.232 * 170
            t = np.clip((z[ids] - 0.322) / 0.15, 0, 1)
            sy = 232 - 49 * t - 12 * np.minimum(1, abs(travel / 0.232)) ** 4
        else:
            # Use one unobstructed lower roof wing, running from its wall junction to
            # its eave. This conveys material texture; it cannot locate individual
            # tiles on pitches occluded in ground photographs.
            sx = 602 + np.clip(travel / 0.345, -1, 1) * 86
            t = np.clip((z[ids] - 0.181) / 0.052, 0, 1)
            sy = 225 - 18 * t - 5 * ((sx - 520) / 170)
        detail = sample(relief[:, :, None], sx * scale, sy * scale)[:, 0]
        photo = np.clip(photo + 0.63 * detail[:, None], 0, 1)
        if name == "upper":
            # Independent west-facing ground photograph resolves tile courses on the
            # visible central portion of this triangular hip. Mask all nearby foliage.
            fraction = np.clip((z[ids] - 0.322) / (0.472 - 0.322), 0, 1)
            h = 1 - fraction
            ratio = np.clip((1 - y[ids] / d[ids]) / 2, 0, 1)
            wu = 358 + (197 + (534 - 197) * ratio - 358) * h
            wv = 198 + h * (274 + 8 * ratio - 198)
            f = (codes == "west") * np.clip(
                feather[np.rint(wv).astype(int), np.rint(wu).astype(int)] / 5, 0, 1
            )
            hi = sample(west, wu * west.shape[1] / 850, wv * west.shape[1] / 850) / 255
            photo += f[:, None] * (hi - photo)
            counts["upper_west_ground_photo"] = int(np.count_nonzero(f))
        # Keep a soft seam at the original hip ornaments and horizontal ridges.
        seam = np.clip(np.abs(dx[ids] - dy[ids]) / 0.012, 0, 1)
        rgb[ids] += seam[:, None] * (photo - rgb[ids])
        changed[ids] = seam > 0
        counts[name] = {
            s: int(np.count_nonzero(codes == s)) for s in ["east", "west", "north"]
        }
    for i in range(3):
        data[f"f_dc_{i}"][changed] = (rgb[changed, i] - 0.5) / DC
    PlyData([PlyElement.describe(data, "vertex")]).write(output)
    print(json.dumps(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["front", "baseline", "original", "photos", "output"]:
        p.add_argument(k, type=Path)
    apply(**vars(p.parse_args()))
