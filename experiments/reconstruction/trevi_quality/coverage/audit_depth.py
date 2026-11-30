"""Compare candidate depth renders with the public IMC-PT PatchMatch maps."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import tarfile
import zlib

import numpy as np


def extract_members(archive, permitted, output):
    output.mkdir(parents=True, exist_ok=True)
    extracted = []
    with archive.open('rb') as stream:
        try:
            with tarfile.open(fileobj=stream, mode='r|gz') as source:
                for member in source:
                    name = Path(member.name).name
                    if member.isfile() and name in permitted:
                        data = source.extractfile(member).read()
                        if len(data) == member.size:
                            path = output / name
                            path.write_bytes(data)
                            extracted.append(path)
        except (tarfile.ReadError, EOFError, gzip.BadGzipFile, zlib.error):
            pass  # The input is an intentional bounded prefix of a gzip archive.
    return extracted


def colmap_depth(path):
    width, height, channels, data = path.read_bytes().split(b'&', 3)
    width, height = int(width), int(height)
    if int(channels) != 1 or len(data) != 4*width*height:
        raise ValueError(f'Unexpected COLMAP depth format at {path}')
    return np.frombuffer(data, '<f4').reshape(height, width)


def raster_depth(params, camera):
    import torch
    from gsplat import rasterization, rasterization_2dgs
    _, view, k, rgb = camera
    h, w = rgb.shape[:2]
    means = params['means']
    rotations = torch.nn.functional.normalize(params['quats'], dim=1)
    logits = params['opacity'].sigmoid()
    color = params['color'].sigmoid()[None]
    scales = params['logscale']
    with torch.no_grad():
        if 'third_logscale' in params:
            scale = torch.cat((scales, params['third_logscale']), dim=1).exp()
            pixel, alpha, *_ = rasterization(means, rotations, scale, logits, color, view, k, w, h, render_mode='RGB+ED')
        else:
            scale = torch.nn.functional.pad(scales.exp(), (0, 1), value=1.)
            pixel, alpha, *_ = rasterization_2dgs(means, rotations, scale, logits, color, view, k, w, h, render_mode='RGB+ED')
    return pixel[0, :, :, 3].cpu().numpy(), alpha[0, :, :, 0].cpu().numpy()


def validate_scale(points, camera, truth):
    _, view, intrinsics, _ = camera
    transform = view[0].cpu().numpy()
    k = intrinsics[0].cpu().numpy()
    positions = points @ transform[:3, :3].T + transform[:3, 3]
    positions = positions[positions[:, 2] > .05]
    image = positions @ k.T
    coords = np.floor(image[:, :2] / image[:, 2:3]).astype(int)
    x, y = coords.T
    supported = (x >= 0) & (y >= 0) & (x < truth.shape[1]) & (y < truth.shape[0])
    measured = truth[y[supported], x[supported]]
    ref = positions[supported, 2]
    keep = np.isfinite(measured) & (measured > 0)
    if not np.any(keep):
        raise ValueError('No common positive PatchMatch and COLMAP depths')
    return float(np.median(measured[keep] / ref[keep]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive_prefix', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidate', type=Path, nargs='+')
    args = parser.parse_args()
    import pilot
    versions = {}
    for path in args.candidate:
        versions[path.stem] = {k: pilot.cuda(v) for k, v in np.load(path).items()}
    metadata = {c['image_name']: (split, c) for split in ('train', 'test') for c in pilot.b[split]['cameras']}
    allowed = {name + '.photometric.bin' for name in metadata}
    depth_dir = args.output / 'depth-maps'
    depth_paths = extract_members(args.archive_prefix, allowed, depth_dir)
    fitted_views = {c[0] for c in pilot.train}
    results = []
    for path in sorted(depth_paths):
        name = path.name.removesuffix('.photometric.bin')
        split, row = metadata[name]
        width, height = row['image_size']
        stride = max(1, min(width // 96, height // 96))
        truth = colmap_depth(path)
        if truth.shape != (height, width):
            raise ValueError(f'PatchMatch dimensions do not match {name}')
        truth = truth[::stride, ::stride]
        camera = pilot.camera(row)
        scale_ratio = validate_scale(pilot.xyz, camera, truth)
        base = np.isfinite(truth) & (truth > 0)
        predicted = {v: raster_depth(p, camera) for v, p in versions.items()}
        use = base.copy()
        for depth, alpha in predicted.values():
            use &= (alpha >= .60) & np.isfinite(depth) & (depth > 0)
        view = {
            'image': name, 'official_split': split, 'used_in_rgb_training': name in fitted_views,
            'source_map_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'patchmatch_to_sparse_median_scale': scale_ratio,
            'reference_pixels': int(base.sum()), 'common_scored_pixels': int(use.sum()),
            'candidates': {},
        }
        if use.any() and .9 <= scale_ratio <= 1.1:
            for label, (depth, alpha) in predicted.items():
                relative = np.abs(depth[use]-truth[use]) / truth[use]
                view['candidates'][label] = {
                    'relative_abs_median': float(np.median(relative)),
                    'relative_abs_mean': float(np.mean(relative)),
                    'over_15pct_fraction': float(np.mean(relative > .15)),
                    'reference_pixels_alpha_ge_point6': int(np.count_nonzero(base & (alpha >= .6))),
                }
        results.append(view)
    if not results:
        raise SystemExit('The available prefix has no complete matching depth maps')
    report = {
        'protocol': 'Same positive PatchMatch depth and shared alpha>=0.60 pixels. Camera Z in original COLMAP units. No scale fit. PhotoTourism 2020 photometric stereo is a noisy geometry proxy, not laser-scan ground truth. The depth maps were not used in training.',
        'views': results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'depth-check.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
