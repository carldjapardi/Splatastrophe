"""Retain the trained Taj splats near the surveyed surface and restore the fixed deck."""

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from experiments.reconstruction.westmount_surface.fill_gaps import FIELDS


def constrain(surface, trained, output):
    def read(path):
        data = PlyData.read(path)["vertex"]
        return np.column_stack([data[name] for name in FIELDS]).astype("f")

    base, learned = read(surface), read(trained)
    tree = cKDTree(base[:, :3])
    distance, _ = tree.query(learned[:, :3], workers=2)
    flat = (base[:, 2] < 0.19) & (
        np.abs(1 - 2 * (base[:, 11] ** 2 + base[:, 12] ** 2)) > 0.75
    )
    # Hold on to the photographed paving. Mask-based appearance refinement
    # otherwise opens up its broad, sparsely observed horizontal surface.
    preserved = flat | (base[:, 2] < 0.11)
    keep = (distance < 0.065) & ((learned[:, 6] > -2.2) | (distance < 0.018))
    # Retain learned footprints and opacity on the eaves, walls and dome.
    # Add the fixed paving under the fit to cover the sparsely seen floor.
    rows = np.vstack([base[preserved], learned[keep]])
    records = (
        np.ascontiguousarray(rows).view([(name, "<f4") for name in FIELDS]).ravel()
    )
    PlyData([PlyElement.describe(records, "vertex")]).write(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["surface", "trained", "output"]:
        p.add_argument(key, type=Path)
    constrain(**vars(p.parse_args()))
