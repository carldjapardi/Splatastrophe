"""Measure the small pure-tangent-scale edit against the same current model and cameras."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, binary_fill_holes

here = Path(__file__).parent
runs = here.parent / "viewer" / "out"
labels = ("fountain-seam", "basin-rim", "arch", "overview")
results = {}
sheet = Image.new("RGB", (1200, 330 * len(labels)), "#17202a")
font = ImageDraw.Draw(sheet)
for i, region in enumerate(labels):
    baseline = runs / ("catalog-800" if region == "overview" else f"current-detail-{region}")
    candidate = runs / f"current-patch-{region}"
    view = "close" if region == "overview" else "front"
    metadata = [(json.loads((run / "render.json").read_text())) for run in (baseline, candidate)]
    for key in ("width", "height", "preset", "views", "version"):
        assert metadata[0][key] == metadata[1][key]
    mask_dir = here / "masks" / ("" if region == "overview" else f"current-detail-{region}")
    mesh = np.isfinite(np.load(mask_dir / f"{view}-depth.npy"))
    interior = binary_erosion(mesh, iterations=6)
    holes = binary_erosion(binary_fill_holes(mesh) & ~mesh, iterations=2)
    results[region] = {}
    for size in (0, .7, 2):
        key = f"{view}-size{size:g}-fill0"
        first, second = [np.asarray(Image.open(run / f"{key}.png").convert("RGB"), dtype="f")
                         for run in (baseline, candidate)]
        delta = np.abs(first - second)
        stats = {}
        for label, run in (("baseline", baseline), ("candidate", candidate)):
            black = np.asarray(Image.open(run / f"{key}-black.png").convert("RGB"), dtype="f")
            white = np.asarray(Image.open(run / f"{key}-white.png").convert("RGB"), dtype="f")
            alpha = 1 - (white - black).mean(axis=2) / 255
            stats[label] = {"below_90_percent_alpha": int((interior & (alpha < .90)).sum()),
                            "below_95_percent_alpha": int((interior & (alpha < .95)).sum()),
                            "hole_core_above_50_percent_alpha": int((holes & (alpha >= .50)).sum())}
        results[region][str(size)] = {
            **stats,
            "supported_interior_pixels": int(interior.sum()),
            "mesh_hole_core_pixels": int(holes.sum()),
            "changed_rgb_pixels": int((delta.max(axis=2) > 0).sum()),
            "changed_rgb_pixels_by_8_or_more": int((delta.max(axis=2) >= 8).sum()),
            "max_channel_difference": int(delta.max()),
        }
        if size == 0:
            for j, (frame, label) in enumerate(zip((first, second, np.minimum(delta*8, 255)), ("Current composite", "95-splat width edit", "Absolute RGB difference ×8"))):
                x, y = j * 400, i * 330
                sheet.paste(Image.fromarray(frame.astype("uint8")).resize((400, 300), Image.Resampling.LANCZOS), (x, y))
                font.text((x+7,y+308), f"{region} | {label}", fill="white")
(here / "current_patch_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
sheet.save(here / "current-patch-comparison.jpg", quality=95)
print(json.dumps({view: values["0"] for view, values in results.items()}, indent=2))
