"""Compare the same trained 2DGS PLY rendered with disks and thin 3D Gaussians."""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path('out')
runs = [root / '2dgs-disks', root / '2dgs-thin-3d']
reports = [json.loads((run / 'render.json').read_text()) for run in runs]
assert [report['twoDimensional'] for report in reports] == [True, False]
for key in ('assetPath', 'width', 'height', 'preset', 'views'):
    assert reports[0][key] == reports[1][key], key

sheet = Image.new('RGB', (800, 1344), '#17202a')
draw = ImageDraw.Draw(sheet)
font = ImageFont.load_default(size=17)
results = {}
for i, view in enumerate(('front', 'close', 'distant', 'rear')):
    key = f'{view}-size0-fill0'
    rendered = []
    for j, label in enumerate(('Native disk mode', 'Thin 3D mode')):
        with Image.open(runs[j] / f'{key}.png') as image:
            image = image.convert('RGB')
        rendered.append(np.asarray(image, dtype=np.int16))
        y, x = i * 336, j * 400
        draw.text((x + 10, y + 8), f'{view.capitalize()} · {label}', font=font, fill='#fff')
        sheet.paste(image.resize((400, 300), Image.Resampling.LANCZOS), (x, y + 36))
    delta = np.abs(rendered[0] - rendered[1])
    results[view] = {
        'mean_rgb_delta_of_255': round(float(delta.mean()), 3),
        'changed_px_by_at_least_8_levels': int((delta.max(axis=2) >= 8).sum()),
        'native_disk_p50_draw_plus_readback_ms': round(float(np.median(reports[0]['timings'][key])), 3),
        'thin_3d_p50_draw_plus_readback_ms': round(float(np.median(reports[1]['timings'][key])), 3),
    }
sheet.save(root / '2dgs-browser-comparison.jpg', quality=94)
(root / '2dgs-browser-metrics.json').write_text(json.dumps(results, indent=2) + '\n')
