"""Audit whether the current Trevi composite has measured native-surface opacity gaps."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, label

here = Path(__file__).parent
runs = here.parent / "viewer" / "out"
checks = {"catalog-800": ("front", "close", "side"),
          "current-detail-fountain-seam": ("front",),
          "current-detail-basin-rim": ("front",),
          "current-detail-arch": ("front",)}
results = {}
for run, views in checks.items():
    if not (runs / run / "render.json").exists():
        continue
    masks = here / "masks" / ("" if run == "catalog-800" else run)
    results[run] = {}
    for view in views:
        depth = np.load(masks / f"{view}-depth.npy")
        interior = binary_erosion(np.isfinite(depth), iterations=3)
        results[run][view] = {}
        for size in [0, .7, 2]:
            f = runs / run / f"{view}-size{size:g}-fill0"
            img = np.asarray(Image.open(f"{f}.png").convert("RGB")).copy()
            white = np.asarray(Image.open(f"{f}-white.png").convert("RGB"), dtype="f")
            black = np.asarray(Image.open(f"{f}-black.png").convert("RGB"), dtype="f")
            alpha = 1 - (white - black).mean(axis=2) / 255
            holes = interior & (alpha < .9)
            components, _ = label(holes)
            counts = np.bincount(components.ravel())[1:]
            report = {"mesh_interior": int(interior.sum()), "below_90_percent_alpha": int(holes.sum()),
                      "below_95_percent_alpha": int((interior & (alpha < .95)).sum()),
                      "largest_components": [
                        {"pixels": int(counts[cid]), "xy": np.argwhere(components == cid + 1).mean(axis=0)[::-1].round(1).tolist()}
                        for cid in np.argsort(counts)[-5:][::-1]]}
            results[run][view][str(size)] = report
            img[holes] = (.35 * img[holes] + .65 * np.array([255, 0, 96])).astype("uint8")
            Image.fromarray(img).save(here / f"{run}-measured-holes-{view}-{size}.png")
(here / "current_coverage_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps({run: {view: masks["0"] for view, masks in views.items()} for run, views in results.items()}, indent=2))
