from pathlib import Path
import json
from PIL import Image
import numpy as np, cv2

d = Path("/tmp/street-structures/west-photo")
rec = json.loads((d / "manifest.json").read_text())["panoramas"]
out = Image.new("RGB", (len(rec) * 256, 272))
records = []
for i, r in enumerate(rec):
    c = r["camera"]
    lat, lon = 51.50048, -0.1243
    e = (lon - c["lng"]) * 69200
    n = (lat - c["lat"]) * 111200
    h = np.rad2deg(np.arctan2(e, n))
    dist = np.hypot(e, n)
    pi = np.arctan2(27, dist)
    f = 680
    y, x = np.indices((768, 768))
    xx = (x - 383.5) / f
    yy = -(y - 383.5) / f
    du = yy * np.cos(pi) + np.sin(pi)
    fw = np.cos(pi) - yy * np.sin(pi)
    im = cv2.imread(str(d / (r["name"] + ".jpg")))
    hh, w = im.shape[:2]
    u = (
        (np.deg2rad(h - c["heading"]) + np.arctan2(xx, fw)) / (2 * np.pi) + 0.5
    ) * w - 0.5
    v = (0.5 - np.arctan2(du, np.hypot(xx, fw)) / np.pi) * hh - 0.5
    im = cv2.remap(
        im, u.astype("f"), v.astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )
    cv2.imwrite(str(d / (str(i) + ".jpg")), im)
    small = Image.fromarray(im[:, :, ::-1])
    small.thumbnail((256, 256))
    out.paste(small, (i * 256, 0))
    records.append(dict(camera=c, pitch=np.rad2deg(pi), heading=h, focal=f, dist=dist))
out.save(d / "sheet.jpg")
(d / "check-cameras.json").write_text(json.dumps(records, indent=2))
