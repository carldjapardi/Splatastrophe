"""Summarize matched Chrome frames and render a visual contact sheet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path)
args = parser.parse_args()
directory = args.directory
render = json.loads((directory / 'render.json').read_text())


def pixels(key: str, suffix: str = '') -> np.ndarray:
    with Image.open(directory / f'{key}{suffix}.png') as image:
        return np.asarray(image.convert('RGB'), dtype=np.int16)


def holes(foreground: np.ndarray) -> np.ndarray:
    padded = Image.fromarray(np.pad(foreground, 1).astype('uint8')).copy()
    ImageDraw.floodfill(padded, (0, 0), 2)
    flooded = np.asarray(padded)
    assert flooded[0, 0] == 2, 'Exterior flood fill failed'
    return flooded[1:-1, 1:-1] == 0


def frame_summary(values: list[float]) -> dict:
    if not values:
        return {}
    return {'samples': len(values), 'p50_ms': round(float(np.percentile(values, 50)), 3),
            'p95_ms': round(float(np.percentile(values, 95)), 3)}


views: dict[str, list[str]] = {}
for key in render['timings']:
    view = key.split('-')[0]
    views.setdefault(view, []).append(key)

thumb_width = 320
thumb_height = round(thumb_width * render['height'] / render['width'])
columns = max(map(len, views.values()))
sheet = Image.new('RGB', (thumb_width * columns, (thumb_height + 32) * len(views)), '#17202a')
labels = ImageDraw.Draw(sheet)
results = {}
for y, keys in enumerate(views.values()):
    baseline_key = keys[0]
    baseline_rgb = pixels(baseline_key)
    baseline_alpha = 255 - (pixels(baseline_key, '-white') - pixels(baseline_key, '-black')).mean(axis=2)
    baseline_fg = baseline_alpha >= 25.5
    baseline_count = int(baseline_fg.sum())
    assert baseline_count > 500, f'No model was visible for {baseline_key}'
    baseline_holes = holes(baseline_fg)
    for x, key in enumerate(keys):
        rgb = pixels(key)
        alpha = (255 - (pixels(key, '-white') - pixels(key, '-black')).mean(axis=2)).clip(0, 255)
        fg = alpha >= 25.5
        intersection = int((fg & baseline_fg).sum())
        union = int((fg | baseline_fg).sum())
        delta = np.abs(rgb - baseline_rgb)
        results[key] = {
            'foreground_alpha_at_least_10_percent_px': int(fg.sum()),
            'opaque_alpha_at_least_95_percent_px': int((alpha >= 242.25).sum()),
            'integrated_coverage_px': round(float(alpha.sum() / 255), 2),
            'enclosed_empty_px': int(holes(fg).sum()),
            'filled_baseline_enclosed_px': int((fg & baseline_holes).sum()),
            'foreground_added_px': int((fg & ~baseline_fg).sum()),
            'foreground_removed_px': int((~fg & baseline_fg).sum()),
            'silhouette_iou': round(intersection / union, 7),
            'changed_rgb_px': int(delta.max(axis=2).astype(bool).sum()),
            'changed_rgb_px_by_at_least_8_levels': int((delta.max(axis=2) >= 8).sum()),
            'baseline_foreground_mean_rgb_change_255': round(float(delta[baseline_fg].mean()), 4),
            'synchronous_draw_plus_one_pixel_readback': frame_summary(render['timings'][key]),
            'gpu_timer': frame_summary(render.get('gpuTimings', {}).get(key, [])),
        }
        origin = (x * thumb_width, y * (thumb_height + 32))
        frame = Image.fromarray(rgb.astype('uint8')).resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        sheet.paste(frame, origin)
        labels.text((origin[0] + 7, origin[1] + thumb_height + 8), key, fill='white')
sheet.save(directory / 'comparison.jpg', quality=95)
(directory / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n')
