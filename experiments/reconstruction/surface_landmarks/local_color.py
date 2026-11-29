"""Suppress isolated exposure outliers while keeping edges supported by nearby splats."""

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


def clean(source, output):
    ply = PlyData.read(source)["vertex"].data.copy()
    xyz = np.column_stack([ply[k] for k in "xyz"])
    keys = [f"f_dc_{i}" for i in range(3)]
    raw = np.column_stack([ply[k] for k in keys])
    rgb = raw * 0.28209479 + 0.5
    tree = cKDTree(xyz)
    new = rgb.copy()
    for i in range(0, len(xyz), 14000):
        section = slice(i, i + 14000)
        d, idx = tree.query(xyz[section], k=18, workers=2)
        values = rgb[idx[:, 1:]]
        med = np.median(values, axis=1)
        delta = rgb[section] - med
        dispersion = np.median(np.abs(values - med[:, None, :]), axis=1).mean(1)
        residual = abs(delta).mean(1)
        w = 0.90 * np.clip((residual - 1.6 * dispersion - 0.018) / 0.09, 0, 1)
        new[section] -= w[:, None] * delta
    for i, key in enumerate(keys):
        ply[key] = (new[:, i] - 0.5) / 0.28209479
    for i in [0, 1]:
        ply[f"scale_{i}"] += np.log(1.14)
    PlyData([PlyElement.describe(ply, "vertex")]).write(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    clean(**vars(p.parse_args()))
