"""Fill small gaps on compatible tangent planes and adapt footprint to local spacing."""

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from experiments.reconstruction.westmount_surface.fill_gaps import FIELDS, infill


def seal(source, output):
    vertex = PlyData.read(source)["vertex"]
    rows = np.column_stack([vertex[f] for f in FIELDS]).astype("f")
    rows = infill(rows)
    tree = cKDTree(rows[:, :3])
    # Estimate the tangent footprint from the local surface density. Fixed radii
    # leave sparse plaster patches transparent even when dense moldings look solid.
    for start in range(0, len(rows), 16384):
        part = rows[start : start + 16384]
        dist, _ = tree.query(part[:, :3], k=[12], workers=2)
        spacing = dist[:, 0] * np.sqrt(np.pi / 12)
        initial = np.exp(part[:, 7])
        sigma = np.clip(1.04 * spacing, 1.10 * initial, 2.6 * initial)
        part[:, 7:9] = np.log(sigma[:, None])
        part[:, 9] = np.maximum(part[:, 9], np.log(0.20 * sigma))
    rows = np.ascontiguousarray(rows)
    records = rows.view([(name, "<f4") for name in FIELDS]).ravel()
    PlyData([PlyElement.describe(records, "vertex")]).write(output)
    print(f"{len(vertex):,} input, {len(rows):,} sealed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    seal(**vars(parser.parse_args()))
