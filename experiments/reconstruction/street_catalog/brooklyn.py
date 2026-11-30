"""Sample the Brooklyn Bridge suspended spans from 3DEP and registered river views."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from experiments.reconstruction.surface_landmarks.survey_landmarks import save

ORIGIN = (40.70608, -73.99686)


def view(camera, points, offset):
    metadata = camera["camera"]
    lat, lon = ORIGIN
    location = np.array(
        [
            (metadata["lng"] - lon) * 111200 * np.cos(np.deg2rad(lat)),
            (metadata["lat"] - lat) * 111200,
            3,
        ]
    )
    heading, pitch = np.deg2rad([camera["heading"], camera["pitch"]])
    right = np.array([np.cos(heading), -np.sin(heading), 0])
    horizontal = np.array([np.sin(heading), np.cos(heading), 0])
    forward = horizontal * np.cos(pitch) + np.array([0, 0, np.sin(pitch)])
    down = horizontal * np.sin(pitch) - np.array([0, 0, np.cos(pitch)])
    points = points - location
    depth = points @ forward
    uv = (
        np.column_stack((points @ right, points @ down))
        * camera["focal"]
        / np.maximum(depth[:, None], 0.01)
        + 383.5
        + offset
    )
    return uv, depth


def samples(root, folder, station, points, offset):
    stem = root / folder / f"v{station:02d}"
    metadata = json.loads(stem.with_suffix(".json").read_text())
    photo = cv2.imread(str(stem.with_suffix(".jpg")))[:, :, ::-1]
    uv, depth = view(metadata, points, offset)
    valid = (depth > 1) & (uv.min(axis=1) >= 1) & (uv.max(axis=1) < 767)
    ix = np.clip(np.rint(uv).astype(int), 0, 767)
    zbuf = np.full((768, 768), np.inf)
    np.minimum.at(zbuf, (ix[valid, 1], ix[valid, 0]), depth[valid])
    valid &= depth <= zbuf[ix[:, 1], ix[:, 0]] + 2
    return photo[ix[:, 1], ix[:, 0]].astype(float), valid, uv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = np.load(args.capture_root / "brooklyn-bridge" / "laser.npy")
    points = source[:, :3]
    direction = np.array([330.0, -352.0])
    direction /= np.linalg.norm(direction)
    across = np.array([-direction[1], direction[0]])
    relative = points[:, :2] - [-123, 130]
    along = relative @ direction
    cross = relative @ across
    tower = (abs(along) < 13) | (abs(along - 482) < 13)
    # Roadway lower envelope estimated in short sections from the measured traffic lanes.
    stations = np.arange(-200, 690, 4)
    levels = []
    for s in stations:
        heights = points[
            (abs(along - s) < 2)
            & (abs(cross - (s * 0.013 - 1)) < 12)
            & (points[:, 2] > 22)
            & (points[:, 2] < 44),
            2,
        ]
        levels.append(np.percentile(heights, 38) if len(heights) else np.nan)
    levels = np.array(levels)
    ok = np.isfinite(levels)
    deck = np.interp(along, stations[ok], levels[ok])
    keep = (
        (along >= -190)
        & (along <= 680)
        & (abs(cross - (along * 0.013 - 1)) < np.where(tower, 25, 15.8))
        & ((points[:, 2] > deck - 4) | (tower & (points[:, 2] > 1)))
        & (points[:, 2] < 88)
    )
    p = points[keep]
    t = tower[keep]
    dd = deck[keep]
    tree = cKDTree(p)
    normals = np.empty_like(p)
    sigma = np.empty(len(p))
    for start in range(0, len(p), 30000):
        group = slice(start, start + 30000)
        distances, indices = tree.query(p[group], k=12)
        patch = p[indices]
        patch -= patch.mean(axis=1, keepdims=True)
        _, basis = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)
        normals[group] = basis[:, :, 0]
        sigma[group] = np.clip(distances[:, -1] * 0.46, 0.08, 0.72)
    shades = np.clip((source[keep, 3] - 70) / 1300, -0.12, 0.16)
    stone = t & (p[:, 2] > dd + 3)
    gray = np.tile([135.0, 131, 123], (len(p), 1))
    gray[~stone] = [108.0, 99.0, 91.0]
    gray[(p[:, 2] > dd + 5) & ~t] = [113.0, 101.0, 89.0]
    color = gray * (1 + shades[:, None])
    evidence = np.zeros(len(p), bool)
    # Manhattan tower and central deck are visible from Pier 1. The highway conceals
    # most of the second camera, so the latter contributes only its upper tower.
    for directory, station, offset in [
        ("brooklyn-bridge-second", 2, [9, -13]),
        ("brooklyn-bridge", 1, [-13, 31]),
    ]:
        rgb, seen, uv = samples(args.capture_root, directory, station, p, offset)
        if directory == "brooklyn-bridge":
            seen &= stone & (uv[:, 0] < 228) & (uv[:, 1] < 280) & (uv[:, 0] > 55)
        else:
            seen &= (uv[:, 0] > 25) & (uv[:, 0] < 734) & ((p[:, 2] < dd + 2) | t)
        seen &= (rgb.max(1) - rgb.min(1) < 74) & (rgb[:, 2] < rgb[:, 0] * 1.10 + 4)
        color[seen] = rgb[seen]
        evidence |= seen
    ref, seen, _ = samples(args.capture_root, "brooklyn-bridge-second", 3, p, [13, 46])
    valid = seen & evidence
    result = dict(
        survey_returns=int(len(source)),
        kept=int(len(p)),
        photo_colored=int(evidence.sum()),
        reserved_samples=int(valid.sum()),
        reserved_rgb_mae=float(np.abs(color[valid] - ref[valid]).mean()),
    )
    print(json.dumps(result), flush=True)
    local = np.column_stack((along[keep] - 245, cross[keep], p[:, 2])) * 0.01
    oriented = np.column_stack(
        (normals[:, :2] @ direction, normals[:, :2] @ across, normals[:, 2])
    )
    save(args.output, local, oriented, color / 255, sigma * 0.01, thin=0.55)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
