"""Refine surface colors while preserving the full Gaussian geometry."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

SH_DC = 0.28209479
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def trevi_chroma(xyz, rgb, photo, calibration):
    camera = json.loads(calibration.read_text())
    projection = np.asarray(camera["projection"])
    p = xyz @ projection[:, :3].T + projection[:, 3]
    x, y = (p[:, :2] / np.maximum(p[:, 2:], 0.001)).T
    w, h = camera["width"], camera["height"]
    inside = (p[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ids = np.flatnonzero(inside)
    col, row = x[ids].astype(int), y[ids].astype(int)
    depth = np.full((h, w), np.inf, np.float32)
    np.minimum.at(depth, (row, col), p[ids, 2])
    # Limit projection to the first 0.55 m of masonry behind the front sample
    # (projective depth changes by 0.068 per horizontal model unit).
    visible = p[ids, 2] < depth[row, col] + 0.038
    outline = [
        [98, 136],
        [232, 136],
        [242, 89],
        [313, 89],
        [335, 65],
        [353, 40],
        [377, 69],
        [392, 88],
        [462, 88],
        [470, 135],
        [600, 137],
        [599, 313],
        [557, 330],
        [496, 348],
        [406, 353],
        [303, 355],
        [177, 347],
        [102, 328],
    ]
    stone = np.zeros((h, w), np.uint8)
    cv2.fillPoly(stone, [np.asarray(outline, np.int32)], 1)
    ids = ids[visible & (stone[row, col] != 0)]
    # Require both a blue cast in the scan and warm stone at that same
    # location in the photograph. Preserve intensity to retain relief.
    image = (
        Image.open(photo)
        .convert("RGB")
        .resize((w * 3, h * 3), Image.Resampling.LANCZOS)
    )
    image = np.asarray(image).astype(np.float32) / 255
    ref = image[(y[ids] * 3).astype(int), (x[ids] * 3).astype(int)]
    old = rgb[ids]
    take = (
        (old[:, 2] > old[:, 0] + 0.025)
        & (old[:, 2] > old[:, 1] + 0.003)
        & (ref[:, 0] > ref[:, 2] + 0.035)
        & (ref @ LUMA > 0.15)
    )
    ids, ref = ids[take], ref[take]
    corrected = np.clip(ref + (rgb[ids] @ LUMA - ref @ LUMA)[:, None], 0, 1)
    rgb[ids] = 0.12 * rgb[ids] + 0.88 * corrected
    return len(ids)


def taj_outliers(xyz, rgb):
    tree = cKDTree(xyz)
    original = rgb.copy()
    count = 0
    for start in range(0, len(xyz), 16000):
        rows = np.arange(start, min(start + 16000, len(xyz)))
        distance, near = tree.query(xyz[rows], k=25, workers=3)
        values = original[near[:, 1:]]
        level = values @ LUMA
        median = np.median(level, axis=1)
        delta = median - original[rows] @ LUMA
        spread = np.median(abs(level - median[:, None]), axis=1)
        # Restrict corrections to isolated exposure errors on the central
        # mausoleum. The cutoff and robust dispersion protect arch boundaries.
        gate = (
            (abs(xyz[rows, 0]) < 0.70)
            & (abs(xyz[rows, 1]) < 0.70)
            & (xyz[rows, 2] > 0.20)
            & (distance[:, -1] < 0.032)
        )
        weight = gate * 0.75 * np.clip((abs(delta) - 2.5 * spread - 0.035) / 0.08, 0, 1)
        rgb[rows] = np.clip(rgb[rows] + (weight * delta)[:, None], 0, 1)
        count += np.count_nonzero(weight)
    return count


def run(scene, source, output, photo=None, calibration=None):
    data = PlyData.read(source)["vertex"].data.copy()
    xyz = np.column_stack([data[k] for k in "xyz"])
    dc = [f"f_dc_{i}" for i in range(3)]
    original = np.column_stack([data[k] for k in dc]) * SH_DC + 0.5
    rgb = original.copy()
    count = (
        trevi_chroma(xyz, rgb, photo, calibration)
        if scene == "trevi"
        else taj_outliers(xyz, rgb)
    )
    changed = np.any(rgb != original, axis=1)
    for i, key in enumerate(dc):
        data[key][changed] = (rgb[changed, i] - 0.5) / SH_DC
    PlyData([PlyElement.describe(data, "vertex")]).write(output)
    print(scene, count, "selected;", changed.sum(), "changed of", len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["trevi", "taj"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    if args.scene == "trevi" and (args.photo is None or args.calibration is None):
        parser.error("trevi requires --photo and --calibration")
    run(**vars(args))
