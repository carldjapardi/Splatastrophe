"""Convert a credited textured landmark mesh to a centered Z-up surface splat."""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from scipy.stats import qmc

from experiments.reconstruction.clock_surface_splats import bilinear
from experiments.reconstruction.westmount_surface.sample_surface import export


def surfaces(path, bounds):
    scene = trimesh.load_scene(path, process=False)
    for node in sorted(scene.graph.nodes_geometry):
        matrix, key = scene.graph[node]
        mesh = scene.geometry[key]
        v = (
            trimesh.transform_points(mesh.vertices, matrix)
            .astype("f")[:, [0, 2, 1]]
            .copy()
        )
        v[:, 1] *= -1
        faces = mesh.faces
        if bounds is not None:
            faces = faces[
                np.all((v[faces] >= bounds[:3]) & (v[faces] <= bounds[3:]), axis=(1, 2))
            ]
        if not len(faces):
            continue
        geom = v[faces]
        cross = np.cross(geom[:, 1] - geom[:, 0], geom[:, 2] - geom[:, 0])
        area = np.linalg.norm(cross, axis=1)
        valid = area > 1e-12
        if np.any(valid):
            yield v, faces[valid], area[valid].astype("d") * 0.5, cross[valid] / area[
                valid, None
            ], mesh.visual


def convert(source, output, count, bounds=None, yaw=0.0):
    meshes = list(surfaces(source, bounds))
    area = sum(a.sum() for _, _, a, _, _ in meshes)
    if area <= 0:
        raise ValueError("Empty landmark crop")
    values, normals = [], []
    for i, (vertices, faces, weights, n, vis) in enumerate(meshes):
        # Stratified area samples keep distribution stable over long beams and cables.
        amount = max(1, round(count * weights.sum() / area))
        uvw = qmc.Sobol(3, scramble=True, seed=911 + i).random_base2(
            int(np.ceil(np.log2(amount)))
        )[:amount]
        ids = np.searchsorted(np.cumsum(weights), uvw[:, 0] * weights.sum())
        tri = faces[ids]
        s = np.sqrt(uvw[:, 1])
        bary = np.column_stack((1 - s, s * (1 - uvw[:, 2]), s * uvw[:, 2])).astype("f")
        pos = np.einsum("ni,nij->nj", bary, vertices[tri])
        material = getattr(vis, "material", None)
        texture = getattr(material, "baseColorTexture", None)
        factor = getattr(material, "baseColorFactor", None)
        if texture is not None and vis.uv is not None:
            pixel = np.asarray(texture.convert("RGB"))
            uv = np.einsum("ni,nij->nj", bary, vis.uv[tri]) % 1
            color = (
                bilinear(
                    pixel,
                    uv[:, 0] * (pixel.shape[1] - 1.001),
                    (1 - uv[:, 1]) * (pixel.shape[0] - 1.001),
                )
                / 255.0
            )
        elif vis.kind == "vertex":
            color = (
                np.einsum("ni,nij->nj", bary, vis.vertex_colors[tri][:, :, :3]) / 255.0
            )
        else:
            color = np.broadcast_to(
                (
                    np.asarray(factor[:3], "f") / 255
                    if factor is not None
                    else [0.66, 0.63, 0.57]
                ),
                pos.shape,
            ).copy()
            # Bake soft exterior lighting for meshes supplied with unlit solid materials.
            shade = 0.77 + 0.23 * np.clip(
                n[ids] @ np.array([-0.31, -0.41, 0.85]), -1, 1
            )
            color *= shade[:, None]
        values.append(np.column_stack((pos, color)).astype("f"))
        normals.append(n[ids])
    points = np.concatenate(values)
    normals = np.concatenate(normals)
    low, high = points[:, :3].min(axis=0), points[:, :3].max(axis=0)
    origin = (low + high) / 2
    origin[2] = low[2]
    extent = max(high - low)
    points[:, :3] = (points[:, :3] - origin) / extent
    angle = np.deg2rad(yaw)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points[:, :2] = points[:, :2] @ turn.T
    normals[:, :2] = normals[:, :2] @ turn.T
    export(points, normals, area / extent**2, output, normal_sigma=0.00019)
    print(
        "source bounds",
        low,
        high,
        "normalized heights",
        np.quantile(points[:, 2], [0, 0.01, 0.5, 0.99, 1]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=800000)
    p.add_argument("--bounds", type=float, nargs=6)
    p.add_argument("--yaw", type=float, default=0)
    convert(**vars(p.parse_args()))
