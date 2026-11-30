"""Compare simple and visibility-weighted photo fusion on Trevi's sparse geometry."""
import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def sample_view(points, camera):
    image = np.asarray(Image.open(io.BytesIO(base64.b64decode(camera['thumbnail_url'].split(',', 1)[1]))).convert('RGB'))
    height, width, _ = image.shape
    pose = np.reshape(camera['pose'], (3, 4))
    relative = points - pose[:, 3]
    xyz = relative @ pose[:, :3]
    fx, fy, cx, cy = camera['intrinsics']
    nominal_width, nominal_height = camera['image_size']
    stride = max(1, min(nominal_width // 96, nominal_height // 96))
    if (width, height) != (math.ceil(nominal_width / stride), math.ceil(nominal_height / stride)):
        raise ValueError(f"Unexpected thumbnail sampling for {camera['image_name']}")
    ux = (fx * xyz[:, 0] / np.maximum(xyz[:, 2], .01) + cx - .5) / stride
    vy = (fy * xyz[:, 1] / np.maximum(xyz[:, 2], .01) + cy - .5) / stride
    indices = np.flatnonzero((xyz[:, 2] > .15) & (ux >= 1) & (ux < width-1) & (vy >= 1) & (vy < height-1))
    u, v = ux[indices], vy[indices]
    x, y = u.astype(np.int32), v.astype(np.int32)
    depth = xyz[indices, 2]
    zbuffer = np.full((height, width), np.inf)
    np.minimum.at(zbuffer, (y, x), depth)
    visible = depth <= zbuffer[y, x] + np.maximum(.035, .012 * depth)
    indices, u, v = indices[visible], u[visible], v[visible]
    rgb = np.column_stack([map_coordinates(image[:, :, c], [v, u], order=1) for c in range(3)])
    return indices, rgb, relative[indices], image, (v.astype(int), u.astype(int))


def surface_normals(points, eye):
    tree = cKDTree(points)
    distances, neighbors = tree.query(points, k=12, workers=4)
    nearby = points[neighbors]
    nearby -= nearby.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(nearby.transpose(0, 2, 1) @ nearby)
    normals = vectors[:, :, 0]
    toward = np.sum(normals * (eye-points), axis=1) >= 0
    normals *= np.where(toward, 1, -1)[:, None]
    reliability = np.clip(1-3*values[:, 0]/np.maximum(values[:, 1], 1e-9), 0, 1)
    return normals, reliability


def fit_fusion(points, cameras, normals, reliability):
    initial_sum = np.zeros_like(points, dtype=np.float64)
    initial_weight = np.zeros(len(points))
    evidence = []
    for camera in cameras:
        ids, rgb, relative, _, _ = sample_view(points, camera)
        if len(ids) < 100:
            continue
        initial_sum[ids] += rgb
        initial_weight[ids] += 1
        distance = np.linalg.norm(relative, axis=1)
        incidence = np.clip(np.sum(-relative * normals[ids], axis=1) / distance, 0, 1)
        incidence = .35 + .65 * (1-reliability[ids] + reliability[ids]*incidence)
        pixels_per_unit = camera['intrinsics'][0] / camera['image_size'][0] / distance
        evidence.append((ids, rgb, incidence.astype(np.float32), pixels_per_unit.astype(np.float32)))
    simple = initial_sum / np.maximum(initial_weight[:, None], 1)
    refined_sum = np.zeros_like(initial_sum)
    refined_weight = np.zeros_like(initial_weight)
    offsets = []
    for ids, rgb, incidence, sampling in evidence:
        eligible = (initial_weight[ids] >= 4) & (rgb.min(axis=1) > 20) & (rgb.max(axis=1) < 239)
        offset = (np.median(simple[ids[eligible]]-rgb[eligible], axis=0)
                  if np.any(eligible) else np.zeros(3))
        offset = np.clip(offset, -42, 42)
        offsets.append(offset)
        corrected = np.clip(rgb + offset, 0, 255)
        residual = np.mean(np.abs(corrected - simple[ids]), axis=1)
        # RGB outliers are commonly transient occluders or strong shading.
        robust = 1/(1 + (residual/32)**2)
        weight = incidence**2 * np.clip(sampling/.075, .35, 2.25) * robust
        refined_sum[ids] += corrected * weight[:, None]
        refined_weight[ids] += weight
    refined = refined_sum / np.maximum(refined_weight[:, None], 1e-8)
    return simple, refined, initial_weight, offsets


def draw_panel(path, examples):
    canvas = Image.new('RGB', (930, 166 * len(examples) + 60), '#111b29')
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 10), "Trevi Fountain: photo color on fixed sparse points", fill='white', font_size=24)
    for num, label in enumerate(('Held-out photo', 'Uniform blend', 'Exposure + visibility weighting', 'Points scored')):
        draw.text((18 + num * 225, 42), label, fill='#bdc9dc', font_size=15)
    for row, (ref, samples, a, b) in enumerate(examples):
        for col, img in enumerate((ref, a, b, samples)):
            thumb = Image.fromarray(img)
            thumb.thumbnail((218, 152), Image.Resampling.NEAREST)
            # Enlarge the deliberately low-resolution source for legibility.
            if max(thumb.size) < 150:
                new_width = min(212, int(150*thumb.width/thumb.height))
                thumb = thumb.resize((new_width, int(new_width*thumb.height/thumb.width)), Image.Resampling.NEAREST)
            canvas.paste(thumb, (18+col*225, 66+166*row))
    canvas.save(path)


def score(points, test, simple, refined, evidence):
    reports = []
    examples = []
    for camera in test:
        ids, rgb, relative, image, (y, x) = sample_view(points, camera)
        depth = np.linalg.norm(relative, axis=1)
        # Pick the closest point per image pixel and keep common observed support.
        order = np.argsort(depth)
        _, first = np.unique((y*image.shape[1]+x)[order], return_index=True)
        chosen = order[first]
        chosen = chosen[evidence[ids[chosen]] >= 3]
        expected = rgb[chosen]
        p = ids[chosen]
        errors_a = np.abs(simple[p]-expected)
        errors_b = np.abs(refined[p]-expected)
        if len(p) == 0:
            continue
        reports.append({
            'image': camera['image_name'], 'scored_pixels': len(p),
            'uniform_mae': float(np.mean(errors_a)), 'weighted_mae': float(np.mean(errors_b)),
            'uniform_mse': float(np.mean(errors_a**2)), 'weighted_mse': float(np.mean(errors_b**2)),
        })
        if len(examples) < 4 and len(p) >= 1000:
            a, b, support = [np.full_like(image, 20) for _ in range(3)]
            x, y = x[chosen], y[chosen]
            a[y, x] = np.rint(simple[p]).astype(np.uint8)
            b[y, x] = np.rint(refined[p]).astype(np.uint8)
            support[y, x] = (102, 220, 171)
            examples.append((image, support, a, b))
    return reports, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('visibility_data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--train-cameras', type=int, default=240)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(args.bundle.read_text())
    points = np.load(args.visibility_data)['points']
    train = bundle['train']['cameras']
    # Uniform azimuth subsampling preserves both oblique ends of the collection.
    train = sorted(train, key=lambda c: np.arctan2(c['pose'][3], 9.5-c['pose'][11]))
    indices = np.linspace(0, len(train)-1, min(len(train), args.train_cameras)).astype(int)
    train = [train[i] for i in indices]
    eye = np.median([[c['pose'][i] for i in (3, 7, 11)] for c in train], axis=0)
    normals, reliability = surface_normals(points, eye)
    simple, refined, evidence, offsets = fit_fusion(points, train, normals, reliability)
    rows, samples = score(points, bundle['test']['cameras'], simple, refined, evidence)
    counts = [r['scored_pixels'] for r in rows]
    report = {
        'train_cameras': [c['image_name'] for c in train], 'test_cameras': len(rows),
        'scored_pixels': int(sum(counts)),
        'training_points': len(points), 'joint_geometry_provenance': 'upstream COLMAP sparse cloud can use all photo observations',
        'appearance_protocol': 'Train-only RGB, shared fixed sparse positions, same scored pixel IDs, no held-out exposure fitting. Thumbnails at the distributed resolution.',
        'median_abs_exposure_offset': float(np.median(np.abs(offsets))),
        'weighted_better_views': sum(r['weighted_mae'] < r['uniform_mae'] for r in rows),
        'views': rows,
    }
    for variant in ('uniform', 'weighted'):
        report[variant] = {
            'mae': float(np.average([r[f'{variant}_mae'] for r in rows], weights=counts)),
            'psnr_db': float(10*np.log10(255**2/np.average([r[f'{variant}_mse'] for r in rows], weights=counts))),
        }
    (args.output/'appearance.json').write_text(json.dumps(report, indent=2)+'\n')
    draw_panel(args.output/'appearance.png', samples)
    print({k: v for k, v in report.items() if k not in ('train_cameras', 'views')})


if __name__ == '__main__':
    main()
