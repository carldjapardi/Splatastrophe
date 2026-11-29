"""Color the open lattice from the elevation-dependent palette of the Paris scan."""

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation


def color_lattice(lattice, scan, output):
    structure = PlyData.read(lattice)["vertex"].data.copy()
    photo = PlyData.read(scan)["vertex"].data
    dc = [f"f_dc_{i}" for i in range(3)]
    rgb = np.column_stack([photo[key] for key in dc]) * 0.28209479 + 0.5
    # Exclude vegetation and roads at the feet. Use even height intervals
    # so that the much wider lower stories do not dominate the summit.
    levels = np.linspace(0.065, 0.99, 90)
    palette = np.array(
        [np.median(rgb[np.abs(photo["z"] - z) < 0.025], axis=0) for z in levels]
    )
    palette = median_filter(palette, size=(5, 1), mode="nearest")
    colors = np.column_stack(
        [np.interp(structure["z"], levels, palette[:, i]) for i in range(3)]
    )
    normals = Rotation.from_quat(
        np.column_stack([structure[f"rot_{i}"] for i in range(4)]), scalar_first=True
    ).apply([0, 0, 1])
    light = normals @ np.array([0.40, 0.32, 0.85])
    # The scan contains cast shadow. Estimate a sunlit and shaded color at
    # each elevation and recover contrast on the individual sampled beams.
    bright = np.array(
        [np.quantile(rgb[np.abs(photo["z"] - z) < 0.025], 0.84, axis=0) for z in levels]
    )
    bright = median_filter(bright, size=(5, 1), mode="nearest")
    sun = np.column_stack(
        [np.interp(structure["z"], levels, bright[:, i]) for i in range(3)]
    )
    exposure = np.clip(0.50 + 0.65 * light, 0, 1)[:, None]
    colors = 0.82 * colors * (1 - exposure) + sun * exposure
    for i, key in enumerate(dc):
        structure[key] = (np.clip(colors[:, i], 0, 1) - 0.5) / 0.28209479
    PlyData([PlyElement.describe(structure, "vertex")]).write(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["lattice", "scan", "output"]:
        parser.add_argument(name, type=Path)
    color_lattice(**vars(parser.parse_args()))
