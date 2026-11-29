"""Sample a photo-textured glTF scene into Z-up Gaussian splats."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from experiments.reconstruction.westmount_surface.sample_surface import export, sample_triangles


def mesh_triangles(source):
    scene = trimesh.load_scene(source, process=False)
    # glTF is Y-up. Rotate into the playground's Z-up landmark frame.
    z_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        xyz = trimesh.transform_points(mesh.vertices, transform).astype(np.float32) @ z_up.T
        if mesh.visual.kind == 'texture':
            color = mesh.visual.to_color().vertex_colors
        elif mesh.visual.kind == 'vertex':
            color = mesh.visual.vertex_colors
        else:
            raise ValueError(f'Mesh {name} has no photo texture or vertex colors')
        vertices = np.column_stack((xyz, color[:, :3].astype(np.float32) / 255))
        yield vertices[mesh.faces]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--min', nargs=3, type=float, required=True)
    parser.add_argument('--max', nargs=3, type=float, required=True)
    parser.add_argument('--max-edge', type=float, help='Drop triangles with an edge longer than this scene-unit limit')
    parser.add_argument('--count', type=int, default=500_000)
    parser.add_argument('--seed', type=int, default=20261128)
    args = parser.parse_args()
    if args.count <= 0 or np.any(np.asarray(args.min) >= args.max):
        parser.error('count and crop extents must be positive')
    if args.max_edge is not None and args.max_edge <= 0:
        parser.error('max-edge must be positive')

    batches = []
    for triangles in mesh_triangles(args.source):
        xyz = triangles[:, :, :3]
        inside = np.all((xyz >= args.min) & (xyz <= args.max), axis=(1, 2))
        if args.max_edge is not None:
            edges = np.linalg.norm(xyz - np.roll(xyz, 1, axis=1), axis=2)
            inside &= np.all(edges <= args.max_edge, axis=1)
        batches.append(triangles[inside])
    triangles = np.concatenate(batches)
    triangles[:, :, 2] -= args.min[2]
    print(f'Kept {len(triangles):,} triangles within the crop')
    points, normals, area = sample_triangles(triangles, args.count, args.seed)
    normal_sigma = 0.00035 * (args.max[2] - args.min[2]) / 3.03
    export(points, normals, area, args.output, normal_sigma=normal_sigma)


if __name__ == '__main__':
    main()
