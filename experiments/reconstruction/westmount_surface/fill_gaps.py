"""Fill undersampled patches of a photo-colored surface with locally colored Gaussians."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


FIELDS = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()


def dot(u, v):
    return np.einsum("ij,ij->i", u, v)


def infill(rows):
    if len(rows) < 4:
        return rows.copy()
    xyz = rows[:, :3]
    normals = Rotation.from_quat(rows[:, 10:], scalar_first=True).apply([0, 0, 1])
    sigma = np.median(np.exp(rows[:, 7]))
    tree = cKDTree(xyz)
    additions = []
    for start in range(0, len(rows), 8192):
        points = xyz[start:start + 8192]
        # Probe successively wider chords. A midpoint between opposing faces of
        # a wall, or across a sharp corner, is not a surface sample.
        ranks = [rank for rank in (4, 8, 16, 32, 64) if rank <= len(rows)]
        _, ends = tree.query(points, k=ranks, workers=2)
        a = np.repeat(np.arange(start, start + len(points)), ends.shape[1])
        b = ends.ravel()
        chord = xyz[b] - xyz[a]
        length = np.linalg.norm(chord, axis=1)
        supported = ((length < 12 * sigma) & (np.abs(dot(normals[a], normals[b])) > 0.8)
                     & (np.abs(dot(chord, normals[a])) < 0.25 * length)
                     & (np.abs(dot(chord, normals[b])) < 0.25 * length))
        mid = (xyz[a[supported]] + xyz[b[supported]]) * 0.5
        nearest, index = tree.query(mid, workers=2)
        sparse = nearest > 0.9 * sigma
        mids, near, indices = mid[sparse], nearest[sparse], index[sparse]
        first, second = a[supported][sparse], b[supported][sparse]
        aligned = ((np.abs(dot(normals[indices], normals[first])) > 0.75)
                   & (np.abs(dot(mids - xyz[indices], normals[indices])) < 0.45 * near))
        fill = rows[indices[aligned]].copy()
        fill[:, :3] = mids[aligned]
        # Interpolate DC color in the same color space as the surface export.
        fill[:, 3:6] = (2 * fill[:, 3:6] + rows[first[aligned], 3:6] + rows[second[aligned], 3:6]) / 4
        radius = np.clip(near[aligned], sigma, 3 * sigma)
        fill[:, 7:9] = np.log(radius[:, None])
        fill[:, 9] = np.log(radius * 0.18)
        additions.append(fill)
    candidates = np.concatenate(additions)
    # Several chords can cross the same gap. Keep one particle per small voxel.
    cells = np.floor(candidates[:, :3] / (1.35 * sigma)).astype(np.int32)
    _, keep = np.unique(cells, axis=0, return_index=True)
    return np.concatenate((rows, candidates[keep]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        header = []
        for line in stream:
            header.append(line.decode("ascii").strip())
            if header[-1] == "end_header":
                break
        count = int(header[2].removeprefix("element vertex "))
        fields = [line.removeprefix("property float ") for line in header[3:-1]]
        if (header[:2] != ["ply", "format binary_little_endian 1.0"] or header[-1] != "end_header"
                or sorted(fields) != sorted(FIELDS)):
            raise ValueError("Expected a little-endian surface Gaussian PLY with DC colors")
        rows = np.fromfile(stream, dtype="<f4").reshape(count, len(fields))
        rows = rows[:, [fields.index(name) for name in FIELDS]]
    result = infill(rows)
    header[3:-1] = [f"property float {name}" for name in FIELDS]
    header[2] = f"element vertex {len(result)}"
    with args.output.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        result.tofile(stream)
    print(f"{count:,} original + {len(result) - count:,} fill = {len(result):,} Gaussians")


if __name__ == "__main__":
    main()
