"""Remove a parked car and detached specks from the Westmount surface crop."""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        header = b""
        for line in stream:
            header += line
            if line.strip() == b"end_header":
                break
        points = np.fromfile(stream, dtype="<f4").reshape(-1, 14)
    x, y, z = points[:, :3].T
    car = (x >= -2.35) & (x <= -1.55) & (y >= 3.30) & (y <= 3.88) & (z <= 0.35)
    retained = points[~car]
    xyz = retained[:, :3]
    indices = np.floor((xyz - xyz.min(axis=0)) / 0.04).astype(int)
    occupancy = np.zeros(indices.max(axis=0) + 1, dtype=bool)
    occupancy[tuple(indices.T)] = True
    labels, _ = label(occupancy, structure=np.ones((3, 3, 3), dtype=bool))
    parts = labels[tuple(indices.T)]
    largest = int(np.argmax(np.bincount(parts)))
    result = retained[parts == largest]
    header = re.sub(rb"(?m)^element vertex \d+$", f"element vertex {len(result)}".encode(), header)
    with args.output.open("wb") as stream:
        stream.write(header)
        result.tofile(stream)
    print(f"{len(points)} input, {int(car.sum())} car-crop removals, "
          f"{len(retained) - len(result)} detached splats, {len(result)} exported.")


if __name__ == "__main__":
    main()
