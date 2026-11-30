from views import view
import cv2, numpy as np, json
from pathlib import Path

d = Path("rome-neighbors")
root = d / "perspective"
root.mkdir(exist_ok=True)
for i, row in enumerate(json.load(open(d / "manifest.json"))["panoramas"]):
    m = row["camera"]
    bearing = np.rad2deg(
        np.arctan2((12.492347 - m["lng"]) * 82965, (41.890267 - m["lat"]) * 111079)
    )
    frac = (0.5 + (bearing - m["heading"]) / 360) % 1
    im = cv2.imread(str(d / f"pano_{i:03}.jpg"))
    a, f = view(im, frac, 16, 95)
    cv2.imwrite(str(root / f"{i}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 96])
