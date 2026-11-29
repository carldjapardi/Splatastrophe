"""Bake a photo-colored mesh from a registered COLMAP photo set."""

import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path)
    parser.add_argument('sparse', type=Path)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('crop', type=Path)
    parser.add_argument('--max-size', type=int, default=1024)
    parser.add_argument('--reuse-depth', action='store_true', help='Reuse existing calibrated depth and normal maps')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    region = json.loads(args.crop.read_text())
    basis = np.asarray(region['basis_rows'])
    origin = np.asarray(region['origin'])
    corners = np.array(np.meshgrid(*zip(region['min'], region['max']))).reshape(3, -1).T
    world = corners @ basis + origin

    if args.reuse_depth:
        if not (args.workspace / 'stereo' / 'depth_maps').is_dir():
            parser.error('Existing depth maps are required with --reuse-depth')
    else:
        reconstruction = pycolmap.Reconstruction(args.sparse)
        image_names = sorted(reconstruction.image(i).name for i in reconstruction.reg_image_ids())
        for name in image_names:
            if not (args.images / name).is_file():
                raise FileNotFoundError(args.images / name)
        if not pycolmap.has_cuda:
            raise RuntimeError('Dense PatchMatch requires a CUDA-enabled PyCOLMAP build')
        args.workspace.mkdir(exist_ok=False, parents=True)
        print(f'Preparing {len(image_names)} registered photos and {reconstruction.num_points3D()} sparse points', flush=True)
        pycolmap.undistort_images(
            args.workspace, args.sparse, args.images, image_names=image_names,
            num_patch_match_src_images=8, num_threads=args.threads,
            undistort_options=pycolmap.UndistortCameraOptions(max_image_size=args.max_size),
        )
        pycolmap.patch_match_stereo(args.workspace, options=pycolmap.PatchMatchOptions(
            gpu_index='0', max_image_size=args.max_size, num_iterations=4,
            geom_consistency=True, cache_size=4, num_threads=args.threads,
        ))
    mesh_path = args.workspace / 'surface.ply'
    fused_path = args.workspace / 'fused.ply'
    pycolmap.stereo_fusion(
        fused_path, args.workspace, output_type='ply',
        options=pycolmap.StereoFusionOptions(
            num_threads=args.threads, min_num_pixels=3, bounding_box=(world.min(0), world.max(0)),
        ),
    )
    pycolmap.poisson_meshing(fused_path, mesh_path, options=pycolmap.PoissonMeshingOptions(
        depth=10, trim=6, color=True, num_threads=args.threads,
    ))
    if not mesh_path.is_file() or mesh_path.stat().st_size == 0:
        raise RuntimeError('COLMAP did not produce a photo-colored mesh')


if __name__ == '__main__':
    main()
