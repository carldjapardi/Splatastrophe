"""Convert a photo-colored PLY triangle surface to Gaussians in landmark coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from experiments.reconstruction.westmount_surface.sample_surface import export, sample_triangles


def vertex_xyz(data):
    return np.column_stack([data[axis] for axis in 'xyz']).astype(np.float32)


def crop_triangles(mesh, dense, crop, max_gap):
    basis = np.asarray(crop['basis_rows'], dtype=np.float32)
    origin = np.asarray(crop['origin'], dtype=np.float32)
    mesh_xyz = (vertex_xyz(mesh['vertex'].data) - origin) @ basis.T
    dense_xyz = (vertex_xyz(dense['vertex'].data) - origin) @ basis.T
    colors = np.column_stack([mesh['vertex'].data[channel] for channel in ('red', 'green', 'blue')])
    vertices = np.column_stack((mesh_xyz, colors.astype(np.float32) / 255))
    faces = mesh['face'].data['vertex_indices']
    if np.any([len(face) != 3 for face in faces]):
        raise ValueError('The PLY mesh must contain triangles')
    indices = np.stack(faces)
    crop_min, crop_max = np.asarray(crop['min']), np.asarray(crop['max'])
    within = np.all((mesh_xyz >= crop_min) & (mesh_xyz <= crop_max), axis=1)
    support, _ = cKDTree(dense_xyz).query(mesh_xyz, distance_upper_bound=max_gap, workers=4)
    keep = np.all((within & np.isfinite(support))[indices], axis=1)
    print(f'Kept {np.count_nonzero(keep):,} of {len(indices):,} triangles within the crop and dense support.')
    triangles = vertices[indices[keep]]
    triangles[:, :, 2] -= crop_min[2]
    return triangles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', type=Path)
    parser.add_argument('dense', type=Path, help='The fused cloud used to reconstruct the mesh')
    parser.add_argument('crop', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--count', type=int, default=500_000)
    parser.add_argument('--seed', type=int, default=20261128)
    parser.add_argument('--max-gap', type=float, required=True, help='Maximum vertex distance to a fused sample')
    args = parser.parse_args()
    if args.max_gap <= 0 or args.count <= 0:
        parser.error('count and max-gap must be positive')

    crop = json.loads(args.crop.read_text())
    triangles = crop_triangles(PlyData.read(args.mesh), PlyData.read(args.dense), crop, args.max_gap)
    points, normals, area = sample_triangles(triangles, args.count, args.seed)
    normal_sigma = 0.00035 * (max(crop['max'][2] - crop['min'][2], 1e-6) / 3.03)
    export(points, normals, area, args.output, normal_sigma=normal_sigma)


if __name__ == '__main__':
    main()
