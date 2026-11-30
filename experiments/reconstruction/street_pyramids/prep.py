import os
from pathlib import Path
import json, numpy as np, cv2
from PIL import Image, ImageDraw

D = Path(os.environ.get("STREET_PYRAMIDS_WORKSPACE", "/tmp/street-pyramids"))
centers = {"giza": (29.979175, 31.13420), "castillo": (20.68291, -88.56865)}


def frame(heading, pitch):
    h, p = np.deg2rad([heading, pitch])
    return np.array(
        [
            [np.cos(h), -np.sin(h), 0],
            [-np.sin(h) * np.sin(p), -np.cos(h) * np.sin(p), np.cos(p)],
            [np.sin(h) * np.cos(p), np.cos(h) * np.cos(p), np.sin(p)],
        ]
    )


def prepare(name, wide=False):
    first = D / (name + "-photos")
    second = D / (name + "-extra-photos")
    ref = [
        (src, row)
        for src in [first, second]
        for row in json.loads((src / "manifest.json").read_text())["panoramas"]
    ]
    out = D / (name + ("-wide" if wide else "-views"))
    out.mkdir(exist_ok=True)
    sheet = Image.new("RGB", (4 * 300, ((len(ref) + 3) // 4) * 244))
    draw = ImageDraw.Draw(sheet)
    recs = []
    for i, entry in enumerate(ref):
        src, entry = entry
        c = entry["camera"]
        lat, lon = centers[name]
        cam = np.array(
            [
                (c["lng"] - lon) * 111200 * np.cos(np.deg2rad(lat)),
                (c["lat"] - lat) * 111200,
                2.1,
            ]
        )
        v = -cam
        v[2] = 20 if name == "giza" else 8
        heading = np.rad2deg(np.arctan2(v[0], v[1]))
        pitch = np.rad2deg(np.arctan2(v[2], np.linalg.norm(v[:2])))
        rot = frame(heading, pitch)
        foc = 170 if name == "giza" else (195 if wide else 315)
        yy, xx = np.indices((600, 800))
        rays = (
            np.stack([(xx - 400) / foc, -(yy - 300) / foc, np.ones_like(xx)], 2) @ rot
        )
        h = np.arctan2(rays[:, :, 0], rays[:, :, 1]) - np.deg2rad(c["heading"])
        el = np.arctan2(rays[:, :, 2], np.linalg.norm(rays[:, :, :2], axis=2))
        srcim = cv2.imread(str(src / (entry["name"] + ".jpg")))
        hh, ww = srcim.shape[:2]
        img = cv2.remap(
            srcim,
            ((h / (2 * np.pi) + 0.5) * ww % ww).astype("f"),
            ((0.5 - el / np.pi) * hh).astype("f"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        cv2.imwrite(str(out / (str(i) + ".jpg")), img)
        im = Image.fromarray(img[:, :, ::-1])
        im.thumbnail((300, 225))
        x = 300 * (i % 4)
        y = 244 * (i // 4)
        sheet.paste(im, (x, y))
        draw.text(
            (x, y + 225),
            f"{i} heading {heading:.0f} camera {cam[:2].round()}",
            fill="white",
        )
        recs.append(
            dict(
                i=i,
                camera=cam.tolist(),
                rotation=rot.tolist(),
                focal=foc,
                source=c,
                folder=src.name,
                pano=entry["name"],
            )
        )
    sheet.save(D / (name + "-sheet.jpg"))
    (out / "cameras.json").write_text(json.dumps(recs, indent=2))


if __name__ == "__main__":
    for s in centers:
        prepare(s)
    prepare("castillo", wide=True)
