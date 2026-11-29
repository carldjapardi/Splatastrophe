"""Convert cropped XYZRGB triangles to thin Gaussian splats."""

import argparse
from pathlib import Path

import numpy as np


def sample_triangles(triangles, count, seed):
    """Interpolate photo color and normals on area-weighted mesh samples."""
    vertices = triangles[:, :, :3]
    cross = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    area = double_area.astype(np.float64).sum() / 2
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Crop must contain non-degenerate finite triangles")
    rng = np.random.default_rng(seed)
    choice = rng.choice(len(triangles), count, p=double_area.astype(np.float64) / (2*area))
    u, v = rng.random((2, count), dtype=np.float32)
    swap = u+v > 1
    u[swap] = 1-u[swap]
    v[swap] = 1-v[swap]
    faces = triangles[choice]
    points = faces[:, 0] + u[:, None]*(faces[:, 1]-faces[:, 0]) + v[:, None]*(faces[:, 2]-faces[:, 0])
    normals = cross[choice] / double_area[choice, None]
    return points, normals, area


def sample(mesh, count, seed):
    triangles = np.fromfile(mesh, dtype="<f4").reshape(-1, 3, 6)
    points, normals, area = sample_triangles(triangles, count, seed)
    points[:, 0] += 1.1
    points[:, 1] -= 5.2
    return points, normals, area


def export(points, normals, area, output, *, normal_sigma=0.00035):
    count = len(points)
    fields = (
        "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    ).split()
    rows = np.zeros((count, len(fields)), dtype="<f4")
    rows[:, :3] = points[:, :3]
    rows[:, 3:6] = (np.clip(points[:, 3:], 0, 1) - 0.5) / 0.28209479177387814
    rows[:, 6] = 2.7
    rows[:, 7:9] = np.log(0.64*np.sqrt(area/count))
    rows[:, 9] = np.log(normal_sigma)
    q = np.column_stack((1+normals[:, 2], -normals[:, 1], normals[:, 0], np.zeros(count)))
    length = np.linalg.norm(q, axis=1)
    opposite = length < 1e-6
    q[opposite] = (0, 1, 0, 0)
    q[~opposite] /= length[~opposite, None]
    rows[:, 10:] = q
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    head.extend(f"property float {field}" for field in fields)
    head.append("end_header")
    with output.open("wb") as stream:
        stream.write(("\n".join(head)+"\n").encode("ascii"))
        rows.tofile(stream)
    print(f"Sampled {count:,} Gaussians over {area:.2f} SfM square units.")
    print("97% extent", np.percentile(points[:, :3], [1.5, 98.5], axis=0).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("triangles", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=500_000)
    args = parser.parse_args()
    points, normals, area = sample(args.triangles, args.count, 20261128)
    export(points, normals, area, args.output)
