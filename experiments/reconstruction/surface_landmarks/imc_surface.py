"""Fuse IMC-PT's cleaned, calibrated photo depths into a colored landmark mesh."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import pycolmap

from pipeline.reconstruction.validation import split_frames


def observed_surface(image, dense, region, voxel):
    path = dense / 'stereo/depth_maps_clean_300_th_0.10' / (Path(image.name).stem + '.h5')
    with h5py.File(path) as file:
        depth = file['depth'][::3, ::3].astype(np.float32)
        full_height, full_width = file['depth'].shape
    with Image.open(dense / 'images' / image.name) as photo:
        rgb = np.asarray(photo.convert('RGB').resize((full_width, full_height)))[::3, ::3]
    camera = image.camera
    if camera.model_name != 'PINHOLE':
        raise ValueError(f'Expected undistorted pinhole image: {image.name}')
    fx, fy, cx, cy = camera.params
    y, x = np.indices(depth.shape, dtype=np.float32)
    x = ((3*x + 0.5) * camera.width / full_width - cx) / fx
    y = ((3*y + 0.5) * camera.height / full_height - cy) / fy
    cam = np.stack((depth*x, depth*y, depth), axis=-1)
    center = cam[1:-1, 1:-1]
    dx, dy = cam[1:-1, 2:] - cam[1:-1, :-2], cam[2:, 1:-1] - cam[:-2, 1:-1]
    # Reject depth jumps and normals estimated across missing pixels.
    normal = np.cross(dy, dx)
    norm = np.linalg.norm(normal, axis=2)
    valid = ((center[:,:,2] > 0) & (norm > 1e-9)
             & (np.linalg.norm(dx, axis=2) < voxel * 5)
             & (np.linalg.norm(dy, axis=2) < voxel * 5)
             & (np.sum(center * normal, axis=2) < 0))
    pose = image.cam_from_world()
    xyz = (center[valid] - pose.translation) @ pose.rotation.matrix()
    normals = (normal[valid] / norm[valid, None]) @ pose.rotation.matrix()
    local = (xyz - region['origin']) @ np.asarray(region['basis_rows']).T
    inside = ((local >= region['min']) & (local <= region['max'])).all(axis=1)
    values = np.column_stack((xyz[inside], normals[inside], rgb[1:-1, 1:-1][valid][inside]))
    keys = np.floor(local[inside] / voxel).astype(np.int32)
    unique, idx = np.unique(keys, axis=0, return_index=True)
    return unique, values[idx]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dense', type=Path)
    cli.add_argument('region', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    region = json.loads(args.region.read_text())
    model = pycolmap.Reconstruction(args.dense / 'sparse')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / 'images').symlink_to((args.dense / 'images').resolve(), target_is_directory=True)
    frames = [{'file_path': 'images/' + image.name} for image in model.images.values()]
    (out / 'transforms.json').write_text(json.dumps({'frames': frames}))
    splits = split_frames(out / 'transforms.json', every=10)
    voxel = max(np.subtract(region['max'], region['min'])) / 360
    keys, values = [], []
    for filename in splits['train']:
        image = model.find_image_with_name(filename.removeprefix('images/'))
        cells, samples = observed_surface(image, args.dense, region, voxel)
        keys.append(cells)
        values.append(samples)
    _, bins, counts = np.unique(np.concatenate(keys), axis=0, return_inverse=True, return_counts=True)
    values = np.concatenate(values)
    average = np.column_stack([np.bincount(bins, weights=v) / counts for v in values.T])
    # At least two independent training cameras must support each fused voxel.
    average = average[(counts >= 2) & (np.linalg.norm(average[:, 3:6], axis=1) > 0.55)]
    if len(average) < 1000:
        raise ValueError(f'Insufficient multi-view support: {len(average)} samples')
    average[:, 3:6] /= np.linalg.norm(average[:, 3:6], axis=1)[:, None]
    names = 'x y z nx ny nz red green blue'.split()
    verts = np.empty(len(average), dtype=[(key, '<f4' if i < 6 else 'u1') for i,key in enumerate(names)])
    for i, key in enumerate(names):
        verts[key] = average[:, i] if i < 6 else np.rint(average[:, i])
    PlyData([PlyElement.describe(verts,'vertex')], byte_order='<').write(out / 'fused.ply')
    pycolmap.poisson_meshing(out/'fused.ply', out/'surface.ply', options=pycolmap.PoissonMeshingOptions(
        depth=10, trim=6, color=True, num_threads=4))
    record = {'training': splits['train'], 'validation': splits['validation'], 'test': splits['test'],
              'registered_photos': len(frames), 'voxel_size': voxel, 'fused_samples': len(verts),
              'max_gap': float(voxel * 1.8)}
    (out/'fusion.json').write_text(json.dumps(record,indent=2) + '\n')
    print(f'{len(verts):,} surface samples shared by two or more training views', flush=True)


if __name__ == '__main__':
    main()
