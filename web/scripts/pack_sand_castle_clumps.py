#!/usr/bin/env python3
"""Pack the sand-castle SDF into Rapier clumps at a chosen spacing.

Also marks surface vs interior cells and writes a coarse joint graph:
every vertical stack joint, plus lateral joints that touch a surface
clump. Deep interior joints are omitted so the solver stays lighter.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/sandcastle-artifacts/src")
from build_sandcastle import castle_sdf_displaced

PUBLIC = Path(__file__).resolve().parents[1] / "public" / "models"


def pack(spacing: float, sdf_cut: float | None = None) -> dict:
    if sdf_cut is None:
        sdf_cut = min(0.08, 0.5 * spacing)
    xs = np.arange(-5.6, 5.6 + 1e-6, spacing)
    ys = np.arange(-5.6, 6.2 + 1e-6, spacing)
    zs = np.arange(0.15, 10.05 + 1e-6, spacing)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    pts = grid.reshape(-1, 3)
    distance = np.empty(len(pts))
    step = 200_000
    for start in range(0, len(pts), step):
        distance[start:start + step] = castle_sdf_displaced(pts[start:start + step])
    keep = distance < sdf_cut
    radial = np.hypot(pts[:, 0], pts[:, 1])
    keep &= ~((pts[:, 2] < 0.35) & (radial > 5.5))
    centers = pts[keep]
    sdfs = distance[keep]
    origin = np.array([xs[0], ys[0], zs[0]])
    ijk = np.round((centers - origin) / spacing).astype(np.int32)
    index_of = {tuple(map(int, row)): i for i, row in enumerate(ijk)}
    degree = np.zeros(len(centers), dtype=int)
    for i, (ix, iy, iz) in enumerate(ijk):
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            if (int(ix + dx), int(iy + dy), int(iz + dz)) in index_of:
                degree[i] += 1
    surface = (degree < 6) | (sdfs > -0.55 * spacing) | (centers[:, 2] < spacing)
    joints = []
    for i, (ix, iy, iz) in enumerate(ijk):
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            j = index_of.get((int(ix + dx), int(iy + dy), int(iz + dz)))
            if j is None:
                continue
            # Coarse graph: only joint the surface crust. The interior is a
            # kinematic core until a neighboring clump breaks free.
            if not surface[i] or not surface[j]:
                continue
            mid = 0.5 * (centers[i] + centers[j])
            joints.append({
                "id": f"{i}:{j}",
                "bodyA": i,
                "bodyB": j,
                "kind": "stack" if dz else "side",
                "anchorWorld": mid.tolist(),
            })
    half = 0.5 * spacing * 0.98
    clumps = [{
        "id": int(i),
        "position": centers[i].tolist(),
        "halfExtents": [half, half, half],
        "surface": bool(surface[i]),
    } for i in range(len(centers))]
    material = {
        "name": "damp-sand",
        "notes": (
            "Illustrative damp sand: low tensile and shear strain, low cohesion. "
            f"Rigid clumps at {spacing:.2f} m with a coarse joint graph; "
            "broken clumps also scatter GPU sand grains."
        ),
        "strainLimit": 0.0035,
        "shearStrainLimit": 0.0025,
        "cohesion": 0.15,
        "unsupportedDelay": 0.04,
        "slendernessImperfection": 0.08,
        "breakAngle": 0.18,
        "breakSeparationScale": 0.25,
        "density": 1600,
        "friction": 0.7,
        "restitution": 0.02,
        "linearDamping": 0.18,
        "angularDamping": 0.45,
        "fixedTimestep": 1 / 60,
        "sleepLinearThreshold": 0.04,
        "sleepAngularThreshold": 0.08,
        "chunkGroup": "none-grid-clumps",
        "spacing_m": spacing,
    }
    return {
        "spacing": spacing,
        "count": len(clumps),
        "jointCount": len(joints),
        "surfaceCount": int(surface.sum()),
        "halfExtents": [half, half, half],
        "aabb": {"min": centers.min(0).tolist(), "max": centers.max(0).tolist()},
        "material": material,
        "clumps": clumps,
        "joints": joints,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacing", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=PUBLIC / "sand-castle-clumps.json")
    args = parser.parse_args()
    payload = pack(args.spacing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload) + "\n")
    print(json.dumps({
        "path": str(args.out),
        "spacing": payload["spacing"],
        "count": payload["count"],
        "surfaceCount": payload["surfaceCount"],
        "jointCount": payload["jointCount"],
        "halfExtents": payload["halfExtents"],
        "bytes": args.out.stat().st_size,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
