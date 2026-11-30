"""Rebuild Florence's David from registered museum photographs and masks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label
from skimage.measure import marching_cubes

from experiments.reconstruction.westmount_surface.sample_surface import export


def project(points, frame):
    camera = points @ np.array(frame["R"], np.float32).T + np.array(
        frame["t"], np.float32
    )
    x, y, depth = camera.T
    x, y = x / depth, y / depth
    k1, k2, p1, p2 = frame["dist"]
    radius = x * x + y * y
    radial = 1 + radius * (k1 + k2 * radius)
    intrinsics = frame["K"]
    u = np.rint(
        intrinsics[0][0] * (x * radial + 2 * p1 * x * y + p2 * (radius + 2 * x * x))
        + intrinsics[0][2]
    ).astype(int)
    v = np.rint(
        intrinsics[1][1] * (y * radial + p1 * (radius + 2 * y * y) + 2 * p2 * x * y)
        + intrinsics[1][2]
    ).astype(int)
    width, height = frame["shape"]
    valid = (u >= 0) & (v >= 0) & (u < width) & (v < height) & (depth > 0)
    return u.clip(0, width - 1), v.clip(0, height - 1), depth, valid


def mask_for(root, frame):
    name = Path(frame["file"]).with_suffix(".png")
    return cv2.imread(str(root / frame["split"] / "masks" / name), 0) > 127


def carve(root, frames):
    step = 0.00094
    lower = np.array([-0.275, 0.325, -0.068])
    axes = [np.arange(a, b, step) for a, b in zip(lower, [-0.10, 0.50, 0.278])]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    points = grid.reshape(-1, 3).astype("f")
    misses = np.zeros(len(points), np.uint8)
    visible = np.zeros_like(misses)
    for frame in frames:
        mask = cv2.dilate(mask_for(root, frame).astype("B"), np.ones((5, 5), "B"))
        for start in range(0, len(points), 150000):
            chunk = slice(start, start + 150000)
            u, v, _, valid = project(points[chunk], frame)
            misses[chunk] += valid & (mask[v, u] == 0)
            visible[chunk] += valid
    occupied = (visible > 12) & (misses <= np.maximum(1, np.floor(0.12 * visible)))
    components, _ = label(occupied.reshape(grid.shape[:3]))
    largest = 1 + np.argmax(np.bincount(components.ravel())[1:])
    surface = gaussian_filter((components == largest).astype("f"), 1.05)
    vertices, faces, normals, _ = marching_cubes(surface, 0.5)
    return (vertices * step + lower)[faces], normals[faces]


def sample(faces, normals):
    areas = 0.5 * np.linalg.norm(
        np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1
    )
    rng = np.random.default_rng(12)
    ids = rng.choice(len(areas), 750000, p=areas / areas.sum())
    a, b = rng.random((2, len(ids)))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    weights = np.stack([1 - a - b, a, b], axis=1)
    points = np.einsum("ij,ijk->ik", weights, faces[ids]).astype("f")
    normal = np.einsum("ij,ijk->ik", weights, normals[ids])
    normal /= np.maximum(0.001, np.linalg.norm(normal, axis=1)[:, None])
    return points, normal, areas.sum()


def photo_colors(root, frames, points, normals):
    colors = np.zeros_like(points)
    weights = np.zeros(len(points))
    for frame in frames:
        mask = mask_for(root, frame)
        image = cv2.imread(str(root / "train/images" / frame["file"]))[:, :, ::-1]
        u, v, z, visible = project(points, frame)
        center = -np.array(frame["R"]).T @ np.array(frame["t"])
        direction = center - points
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        facing = (direction * normals).sum(1).clip(0, 1)
        depth = np.full(mask.shape, 1e5, "f")
        np.minimum.at(depth, (v[visible], u[visible]), z[visible])
        depth = cv2.erode(depth, np.ones((5, 5), "B"))
        visible &= mask[v, u] & (z < depth[v, u] + 0.003)
        gain = np.clip(
            [194, 180, 159] / np.maximum(10, np.median(image[mask], axis=0)), 0.72, 1.4
        )
        weight = (
            visible
            * (0.02 + facing**6)
            * np.clip(frame["K"][0][0] / np.maximum(z, 0.01) / 4000, 0.1, 1.8)
        )
        colors += image[v, u] * gain * weight[:, None]
        weights += weight
    seen = weights > 0
    colors[seen] /= weights[seen, None]
    colors[~seen] = [193, 180, 165]
    return colors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames = json.loads((Path(__file__).parent / "frames.json").read_text())
    train = [frame for frame in frames if frame["split"] == "train"]
    points, normal, area = sample(*carve(args.capture, train))
    colors = photo_colors(args.capture, train, points, normal)
    coords = (points - [-0.185, 0.418, -0.054]) / 0.312
    export(
        np.c_[coords, colors / 255],
        normal,
        area / 0.312**2,
        args.output,
        normal_sigma=0.0015,
    )
    for frame in (f for f in frames if f["split"] == "heldout"):
        mask = mask_for(args.capture, frame)
        u, v, _, valid = project(points, frame)
        occupied = np.zeros(mask.shape, "B")
        occupied[v[valid], u[valid]] = 1
        occupied = cv2.morphologyEx(
            occupied, cv2.MORPH_CLOSE, np.ones((5, 5), "B")
        ).astype(bool)
        print(frame["file"], (occupied & mask).sum() / (occupied | mask).sum())


if __name__ == "__main__":
    main()
