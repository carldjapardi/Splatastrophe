"""Audit Trevi photo coverage in the native Phototourism frame."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw
from plyfile import PlyData


@njit(cache=True)
def visibility(points, poses, intrinsics, image_sizes, min_depth, max_size, bins, target):
    counts = np.zeros(len(points), dtype=np.uint16)
    sectors = np.zeros(len(points), dtype=np.uint16)
    for k in range(len(poses)):
        pose = poses[k]
        width, height = image_sizes[k]
        scale = max_size / max(width, height)
        tw, th = int(np.ceil(width * scale)), int(np.ceil(height * scale))
        fx, fy, cx, cy = intrinsics[k] * scale
        nearest = np.full((th, tw), np.inf, dtype=np.float64)
        projected_x = np.full(len(points), -1, dtype=np.int32)
        projected_y = np.full(len(points), -1, dtype=np.int32)
        depths = np.zeros(len(points))
        offset_x, offset_y, offset_z = pose[:, 3]
        sector = int((np.arctan2(offset_x - target[0], target[2] - offset_z)
                      + np.pi) * bins / (2 * np.pi)) % bins
        for i in range(len(points)):
            x, y, z = points[i, 0]-offset_x, points[i, 1]-offset_y, points[i, 2]-offset_z
            d = x * pose[0, 2] + y * pose[1, 2] + z * pose[2, 2]
            if d <= min_depth:
                continue
            u = int(np.floor(fx * (x * pose[0, 0] + y * pose[1, 0] + z * pose[2, 0]) / d + cx))
            v = int(np.floor(fy * (x * pose[0, 1] + y * pose[1, 1] + z * pose[2, 1]) / d + cy))
            if 0 <= u < tw and 0 <= v < th:
                projected_x[i], projected_y[i], depths[i] = u, v, d
                if d < nearest[v, u]:
                    nearest[v, u] = d
        for i in range(len(points)):
            u = projected_x[i]
            if u >= 0 and depths[i] <= nearest[projected_y[i], u] + max(.05, .025 * depths[i]):
                counts[i] += 1
                sectors[i] |= 1 << sector
    return counts, sectors


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def coverage_image(path, points, centers, seen, target):
    image = Image.new('RGB', (1140, 592), '#101827')
    draw = ImageDraw.Draw(image)
    draw.text((27, 20), 'Trevi Fountain: visibility in the PhotoTourism capture', fill='white', font_size=26)
    draw.text((27, 55), 'Camera positions and sampled sparse points in the original COLMAP coordinate frame', fill='#c3cedb', font_size=17)
    frame = (30, 109, 552, 535)
    front = (588, 109, 1110, 535)
    for rect, title in ((frame, 'Top view (horizontal and depth)'), (front, 'Front view (horizontal and elevation)')):
        draw.rectangle(rect, fill='#182333', outline='#486073')
        draw.text((rect[0], rect[1]-25), title, fill='white', font_size=17)
    def pixels(rect, pts, extent):
        lo = np.asarray(extent[0])
        hi = np.asarray(extent[1])
        frac = (pts-lo)/(hi-lo)
        ok = np.all((frac >= 0) & (frac <= 1), axis=1)
        width, height = rect[2]-rect[0], rect[3]-rect[1]
        xy = np.rint(frac[ok]*[width-2, height-2] + [rect[0]+1, rect[1]+1]).astype(int)
        return xy, ok
    xy, valid = pixels(frame, points[:, [0, 2]], [[-10, -8], [10, 14]])
    draw.point([tuple(x) for x in xy], '#a9b3c1')
    xy, valid = pixels(frame, centers[0][:, [0, 2]], [[-10, -8], [10, 14]])
    for x, y in xy:
        draw.ellipse((x-1, y-1, x+1, y+1), fill='#49b3e8')
    xy, valid = pixels(frame, centers[1][:, [0, 2]], [[-10, -8], [10, 14]])
    for x, y in xy:
        draw.ellipse((x-3, y-3, x+3, y+3), fill='#ffac64', outline='#182333')
    xy, _ = pixels(frame, target[[0, 2]][None, :], [[-10, -8], [10, 14]])
    if len(xy):
        x, y = xy[0]
        draw.line((x-5, y, x+5, y), fill='white')
        draw.line((x, y-5, x, y+5), fill='white')
    xy, valid = pixels(front, points[:, :2], [[-10, -4.5], [10, 3.7]])
    vis = seen[valid]
    for mask, color in ((vis < 1, '#f17676'), ((vis >= 1) & (vis < 3), '#ffac64'),
                        ((vis >= 3) & (vis < 16), '#85a6ce'), (vis >= 16, '#68d6ac')):
        draw.point([tuple(x) for x in xy[mask]], color)
    draw.text((31, 548), 'Blue: train   Orange: test   Cross: facade reference', fill='#c3cedb', font_size=15)
    draw.text((589, 548), 'Camera count   Red: 0   Orange: 1-2   Blue: 3-15   Green: 16+', fill='#c3cedb', font_size=15)
    draw.text((31, 571), 'The front-view map covers registered sparse points. Missing geometry has no points to score.', fill='#9aaec3', font_size=13)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('cloud', type=Path)
    parser.add_argument('split', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(args.bundle.read_text())
    with args.split.open() as stream:
        official = {r['filename']: r['split'] for r in csv.DictReader(stream, delimiter='\t')}
    cloud = PlyData.read(args.cloud)['vertex'].data
    xyz = np.column_stack([cloud[k] for k in 'xyz'])
    crop = np.all((xyz >= [-10, -4.5, 3]) & (xyz <= [10, 3.7, 13]), axis=1)
    xyzc = xyz[crop]
    seed = 20261129
    points = xyzc[np.random.default_rng(seed).choice(len(xyzc), min(80_000, len(xyzc)), replace=False)]
    target = np.array([0., 0., 9.5])
    stats = {
        'inputs_sha256': {p.name: digest(p) for p in (args.bundle, args.cloud, args.split)},
        'frame': 'PhotoTourism/NerfBaselines OpenCV, roughly +z toward facade and +y downward',
        'target': target.tolist(), 'train_points_scored': len(points), 'source_points': len(xyz),
        'source_points_inside_crop': len(xyzc), 'seed': seed, 'splits': {},
        'visibility_limits': '160px frustum and sparse same-cell depth proxy. No upstream feature tracks, dense occluders, or surface visibility beyond sampled points.',
    }
    centers = []
    for split in ('train', 'test'):
        cameras = bundle[split]['cameras']
        for camera in cameras:
            if official.get(camera['image_name']) != split:
                raise ValueError(f'Dataset membership mismatch for {camera["image_name"]}')
        poses = np.array([c['pose'] for c in cameras]).reshape(-1, 3, 4)
        center = poses[:, :, 3].copy()
        centers.append(center)
        offset = center-target
        angle = np.degrees(np.arctan2(offset[:, 0], -offset[:, 2]))
        elevation = np.degrees(np.arctan2(-offset[:, 1], np.linalg.norm(offset[:, [0, 2]], axis=1)))
        gaps = np.diff(np.r_[np.sort(angle), np.min(angle)+360])
        stats['splits'][split] = {
            'camera_count': len(center), 'largest_azimuth_gap_degrees': float(gaps.max()),
            'angle_extent_degrees': [float(angle.min()), float(angle.max())],
            'elevation_extent_degrees': [float(elevation.min()), float(elevation.max())],
            'cameras_on_rear_half': int(np.count_nonzero(offset[:, 2] > 0)),
            'cameras_10deg_above_target': int(np.count_nonzero(elevation > 10)),
            'cameras_per_30deg_sector': np.histogram(angle, bins=np.arange(-180, 181, 30))[0].tolist(),
        }
        if split == 'train':
            intrinsics = np.array([c['intrinsics'] for c in cameras])
            image_sizes = np.array([c['image_size'] for c in cameras])
            seen, sector_bits = visibility(points, poses, intrinsics, image_sizes, .15, 160, 12, target)
            sectors_seen = np.array([i.bit_count() for i in range(4096)])[sector_bits]
            for name, mask in {
                'all': np.ones(len(points), dtype=bool),
                'upper_third_height': points[:, 1] < np.quantile(points[:, 1], 1/3),
                'middle_third_height': (points[:, 1] >= np.quantile(points[:, 1], 1/3))
                                      & (points[:, 1] < np.quantile(points[:, 1], 2/3)),
                'lower_third_height': points[:, 1] >= np.quantile(points[:, 1], 2/3),
            }.items():
                stats['splits'][split][name] = {
                    'samples': int(mask.sum()),
                    'visible_in_at_least_3_views_fraction': float(np.mean(seen[mask] >= 3)),
                    'visible_from_at_least_2_sectors_fraction': float(np.mean(sectors_seen[mask] >= 2)),
                    'median_visible_views': float(np.median(seen[mask])),
                }
    np.savez_compressed(args.output / 'sparse-visibility.npz', points=points, train_visible=seen, train_sector_bits=sector_bits)
    (args.output / 'coverage.json').write_text(json.dumps(stats, indent=2) + '\n')
    coverage_image(args.output / 'coverage.png', points, centers, seen, target)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
