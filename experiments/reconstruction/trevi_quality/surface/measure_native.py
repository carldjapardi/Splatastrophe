"""Measure matched Chrome alpha against held-fixed, exact source triangle projections."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, binary_fill_holes

here = Path(__file__).parent
runs = here.parent / "viewer" / "out"
variants = {"random": "Area random", "poisson": "Poisson disk",
            "poisson-local": "Poisson disk, local widths", "poisson-guarded": "Poisson, guarded edges",
            "westmount-infill": "Random + Westmount infill"}
views = ("front", "close", "side")
manifest = json.loads((runs / "native-random/render.json").read_text())
metrics = {}
sheet = Image.new("RGB", (400 * len(variants), 3 * 329), "#17202a")
draw = ImageDraw.Draw(sheet)
detail = Image.new("RGB", (400 * len(variants), 4 * 217), "#17202a")
details = ImageDraw.Draw(detail)
rois = {
    "Central arch recess": (372, 231, 429, 257),
    "Façade scan seam": (241, 161, 280, 357),
    "Basin": (176, 459, 622, 530),
    "Rockwork": (197, 372, 486, 443),
}

def rgb(run, view, suffix=""):
    return np.asarray(Image.open(run / f"{view}-size0-fill0{suffix}.png").convert("RGB"), dtype=np.int16)

def count_pixels(mask, alpha, threshold):
    return int((mask & (alpha >= threshold)).sum())

for row, view in enumerate(views):
    support = np.isfinite(np.load(here / "masks" / f"{view}-depth.npy"))
    interior = binary_erosion(support, iterations=2)
    holes = binary_fill_holes(support) & ~support
    hole_cores = binary_erosion(holes, iterations=2)
    for column, (variant, name) in enumerate(variants.items()):
        run = runs / f"native-{variant}"
        data = json.loads((run / "render.json").read_text())
        for key in ("width", "height", "preset", "views", "version"):
            assert data[key] == manifest[key]
        frame = rgb(run, view)
        alpha = np.clip((255 - (rgb(run, view, "-white") - rgb(run, view, "-black")).mean(axis=2)) / 255, 0, 1)
        per_view = metrics.setdefault(variant, {})[view] = {
            "interior_pixels": int(interior.sum()),
            "interior_below_90_percent_alpha": int((interior & (alpha < .90)).sum()),
            "interior_below_95_percent_alpha": int((interior & (alpha < .95)).sum()),
            "interior_mean_alpha": float(alpha[interior].mean()),
            "hole_core_pixels": int(hole_cores.sum()),
            "hole_core_above_10_percent_alpha": count_pixels(hole_cores, alpha, .10),
            "hole_core_above_50_percent_alpha": count_pixels(hole_cores, alpha, .50),
        }
        origin = (column * 400, row * 329)
        sheet.paste(Image.fromarray(frame.astype("uint8")).resize((400,300), Image.Resampling.LANCZOS), origin)
        draw.text((origin[0]+8, origin[1]+307), f"{name} | {view}", fill="white")
        if view != "close":
            continue
        per_view["close_rois"] = {}
        for roi_idx, (label, bounds) in enumerate(rois.items()):
            x0,y0,x1,y1 = bounds
            region = np.s_[y0:y1,x0:x1]
            core = hole_cores[region]
            supported = interior[region]
            cropped = Image.fromarray(frame[region].astype("uint8"))
            cropped.thumbnail((392, 187), Image.Resampling.LANCZOS)
            height = min(187, cropped.height * 3)
            width = min(392, round(height / cropped.height * cropped.width))
            cropped = cropped.resize((width, round(width / cropped.width * cropped.height)), Image.Resampling.LANCZOS)
            dest = (column * 400 + (400-width)//2, roi_idx * 217 + 6)
            detail.paste(cropped, dest)
            details.text((column * 400 + 8, roi_idx * 217 + 194), f"{label} | {name}", fill="white")
            per_view["close_rois"][label] = {
                "bounds": bounds,
                "supported_pixels": int(supported.sum()),
                "supported_below_90_percent_alpha": int((supported & (alpha[region] < .90)).sum()),
                "supported_mean_alpha": float(alpha[region][supported].mean()) if supported.any() else None,
                "hole_core_pixels": int(core.sum()),
                "hole_core_above_10_percent_alpha": count_pixels(core, alpha[region], .10),
                "hole_core_above_50_percent_alpha": count_pixels(core, alpha[region], .50),
                "median_rendered_rgb": np.median(frame[region].reshape(-1, 3), axis=0).tolist(),
            }
(here / "raster_metrics.json").write_text(json.dumps({"camera": manifest["preset"], "views": metrics}, indent=2) + "\n")
sheet.save(here / "native-comparison.jpg", quality=95)
detail.save(here / "native-details.jpg", quality=95)
