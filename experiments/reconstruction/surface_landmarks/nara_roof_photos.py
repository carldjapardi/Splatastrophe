"""Register the two south-facing roof surfaces to photographed ridge and eave curves."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

DC = 0.28209479
# Co-ordinates in the 720 x 480 fixed geometry render. Each section has its
# own upper and lower silhouette because the two roof pitches are different.
TIERS = {
    "upper": {
        "dst": [
            [99, 188, 190],
            [116, 174, 196],
            [145, 159, 199],
            [172, 154, 201],
            [210, 137, 203],
            [248, 113, 204],
            [282, 86, 204],
            [298, 74, 204],
            [330, 72, 205],
            [360, 72, 205],
            [390, 72, 205],
            [421, 74, 204],
            [438, 83, 204],
            [478, 111, 203],
            [518, 137, 202],
            [552, 153, 200],
            [578, 157, 199],
            [601, 175, 196],
            [626, 185, 189],
        ],
        "src": [
            [188, 224, 226],
            [204, 218, 230],
            [231, 215, 233],
            [254, 213, 234],
            [283, 206, 235],
            [315, 197, 236],
            [349, 186, 237],
            [369, 179, 237],
            [397, 178, 237],
            [424, 178, 237],
            [450, 178, 237],
            [476, 179, 237],
            [496, 185, 237],
            [529, 197, 236],
            [561, 206, 235],
            [594, 212, 234],
            [620, 215, 232],
            [646, 218, 229],
            [668, 222, 224],
        ],
        "source_width": 850,
        "file": "photo0.jpg",
    },
    "lower": {
        "dst": [
            [25, 312, 314],
            [48, 298, 319],
            [76, 291, 322],
            [100, 281, 324],
            [133, 270, 325],
            [171, 253, 326],
            [195, 253, 326],
            [232, 254, 326],
            [270, 255, 326],
            [288, 255, 326],
            [311, 256, 326],
            [360, 255, 326],
            [409, 256, 326],
            [432, 255, 326],
            [450, 254, 326],
            [490, 254, 325],
            [523, 252, 325],
            [551, 251, 324],
            [583, 265, 323],
            [614, 278, 322],
            [647, 290, 319],
            [675, 301, 317],
            [699, 311, 312],
        ],
        "src": [
            [79, 222, 224],
            [93, 219, 226],
            [127, 214, 228],
            [154, 210, 230],
            [180, 206, 231],
            [211, 201, 232],
            [231, 200, 233],
            [267, 201, 233],
            [300, 201, 233],
            [326, 201, 233],
            [352, 200, 233],
            [414, 200, 233],
            [473, 200, 233],
            [499, 200, 233],
            [520, 201, 233],
            [557, 201, 231],
            [586, 200, 230],
            [615, 200, 230],
            [639, 201, 227],
            [667, 205, 226],
            [699, 207, 224],
            [727, 212, 220],
            [751, 217, 218],
        ],
        "source_width": 850,
        "file": "photo7.jpg",
    },
}
# Exclude the curved karahafu portico and roof-ridge decorations visible on
# the original scan. The background and ceremonial lamps never enter a crop.
GABLE = [
    [274, 300],
    [282, 290],
    [299, 285],
    [307, 270],
    [322, 256],
    [345, 247],
    [357, 241],
    [371, 245],
    [395, 252],
    [408, 268],
    [419, 280],
    [430, 286],
    [450, 290],
    [447, 304],
    [410, 305],
    [403, 325],
    [320, 327],
    [318, 303],
    [287, 304],
]


def project(xyz):
    eye = np.array([0, -1.39, 0.315])
    back = eye - [0, 0, 0.25]
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    q = xyz - eye
    depth = -q @ back
    return 360 + 980 * (q @ right) / depth, 240 - 980 * (q @ up) / depth, depth


def sample(image, x, y):
    xi, yi = x.astype(int), y.astype(int)
    fx, fy = (x - xi)[:, None], (y - yi)[:, None]
    return (
        (1 - fx) * (1 - fy) * image[yi, xi]
        + fx * (1 - fy) * image[yi, xi + 1]
        + (1 - fx) * fy * image[yi + 1, xi]
        + fx * fy * image[yi + 1, xi + 1]
    )


def apply(source, photos, output):
    data = PlyData.read(source)["vertex"].data.copy()
    xyz = np.column_stack([data[k] for k in "xyz"])
    u, v, depth = project(xyz)
    col, row = (
        np.clip(np.rint(u).astype(int), 0, 719),
        np.clip(np.rint(v).astype(int), 0, 479),
    )
    nearest = np.full((480, 720), np.inf, "f")
    np.minimum.at(nearest, (row, col), depth)
    buffer = cv2.erode(nearest, np.ones((3, 3), "uint8"))
    rgb = np.column_stack([data[f"f_dc_{i}"] for i in range(3)]) * DC + 0.5
    changed = np.zeros(len(rgb), bool)
    counts = {}
    for name, spec in TIERS.items():
        dst, src = np.array(spec["dst"]), np.array(spec["src"])
        mask = np.zeros((480, 720), "uint8")
        polygon = np.vstack((dst[:, :2], dst[::-1][:, [0, 2]]))
        cv2.fillPoly(mask, [polygon.astype("int32")], 1)
        if name == "lower":
            cv2.fillPoly(mask, [np.asarray(GABLE, "int32")], 0)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        allowed = (
            (mask[row, col] != 0)
            & (depth < buffer[row, col] + 0.07)
            & (xyz[:, 1] < 0.015)
        )
        allowed &= (
            (xyz[:, 2] > 0.30)
            if name == "upper"
            else ((xyz[:, 2] > 0.151) & (xyz[:, 2] < 0.267))
        )
        ids = np.flatnonzero(allowed)
        x = u[ids]
        high, low = [np.interp(x, dst[:, 0], dst[:, i]) for i in [1, 2]]
        t = np.clip((v[ids] - high) / np.maximum(1, low - high), 0, 1)
        sx = np.interp(x, dst[:, 0], src[:, 0])
        top, bottom = [np.interp(sx, src[:, 0], src[:, i]) for i in [1, 2]]
        sy = top + (bottom - top) * t
        photo = np.asarray(Image.open(photos / spec["file"]).convert("RGB"))
        scale = photo.shape[1] / spec["source_width"]
        color = sample(photo, sx * scale, sy * scale) / 255.0
        weight = np.clip(distance[row[ids], col[ids]] / 2.2, 0, 1)
        rgb[ids] += weight[:, None] * (color - rgb[ids])
        counts[name] = len(ids)
        changed[ids] = True
    for i in range(3):
        data[f"f_dc_{i}"][changed] = (rgb[changed, i] - 0.5) / DC
    PlyData([PlyElement.describe(data, "vertex")]).write(output)
    print(json.dumps(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "photos", "output"]:
        p.add_argument(k, type=Path)
    apply(**vars(p.parse_args()))
