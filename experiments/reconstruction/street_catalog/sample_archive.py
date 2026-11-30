"""Resample a surveyed glTF surface with its original texture and instance transforms."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from experiments.reconstruction.surface_landmarks.survey_landmarks import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=700_000)
    parser.add_argument(
        "--untextured",
        action="store_true",
        help="Show untextured geometry under neutral lighting",
    )
    parser.add_argument(
        "--detail-node",
        help="Prefix of glTF nodes to sample at eight times the terrain density",
    )
    args = parser.parse_args()
    rng = np.random.default_rng(20261129)
    scene = trimesh.load_scene(args.scan, process=False)
    geometries = []
    areas = []
    allocation = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError(f"{name} has no triangle surface")
        xyz = trimesh.transform_points(mesh.vertices, transform)[:, [0, 2, 1]]
        xyz[:, 1] *= -1
        tri = xyz[mesh.faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cross, axis=1) / 2
        geometries.append((mesh, xyz, area))
        areas.append(float(area.sum()))
        allocation.append(
            areas[-1]
            * (8 if args.detail_node and node.startswith(args.detail_node) else 1)
        )
    total = sum(areas)
    if total <= 0:
        raise ValueError("The scan has no decoded surface area")
    counts = rng.multinomial(args.count, np.array(allocation) / sum(allocation))
    positions = []
    normals = []
    colors = []
    radii = []
    for (mesh, xyz, area), count in zip(geometries, counts):
        if not count:
            continue
        idx = rng.choice(len(area), count, p=area / area.sum())
        faces = mesh.faces[idx]
        tri = xyz[faces]
        uv = rng.random((count, 2))
        flip = uv.sum(axis=1) > 1
        uv[flip] = 1 - uv[flip]
        weights = np.column_stack((1 - uv.sum(1), uv))
        points = (tri * weights[:, :, None]).sum(1)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-9)
        if args.untextured:
            key = np.array([0.35, -0.65, 0.67])
            color = np.broadcast_to(
                np.clip(0.60 + 0.27 * (n @ key), 0.31, 0.9)[:, None], (count, 3)
            )
        elif mesh.visual.kind == "texture":
            mat = mesh.visual.material
            image = getattr(mat, "baseColorTexture", None) or getattr(
                mat, "image", None
            )
            if image is None:
                raise ValueError("Missing photo texture")
            tuv = (mesh.visual.uv[faces] * weights[:, :, None]).sum(1)
            color = (
                trimesh.visual.color.uv_to_color(tuv, image)[:, :3].astype(float) / 255
            )
        elif mesh.visual.kind == "vertex":
            color = (mesh.visual.vertex_colors[faces, :3] * weights[:, :, None]).sum(
                1
            ) / 255
        else:
            raise ValueError("Missing photographic color; inspect source geometry")
        positions.append(points)
        colors.append(color)
        normals.append(n)
        if args.detail_node:
            radii.append(np.full(count, np.sqrt(area.sum() / count)))
    p = np.vstack(positions)
    lo = p.min(0)
    hi = p.max(0)
    middle = (lo + hi) / 2
    middle[2] = lo[2]
    scale = 3 / max(hi - lo)
    save(
        args.output,
        (p - middle) * scale,
        np.vstack(normals),
        np.vstack(colors),
        (np.concatenate(radii) if radii else np.sqrt(total / args.count))
        * scale
        * 0.92,
    )


if __name__ == "__main__":
    main()
