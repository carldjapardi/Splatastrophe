import cv2, numpy as np, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from views import view

rows = json.load(open("captures.json"))
out = Path("images")
out.mkdir(exist_ok=True)
for j, row in enumerate(rows):
    yaw = np.rad2deg(
        np.arctan2((-0.00957 - row["lng"]) * 69300, (51.48284 - row["lat"]) * 111200)
    )
    a, f = view(
        cv2.imread(f"p{j:02}.jpg"),
        (0.5 + (yaw - row["heading"]) / 360) % 1,
        17,
        87,
        1280,
        900,
    )
    cv2.imwrite(str(out / f"{j}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 96])
