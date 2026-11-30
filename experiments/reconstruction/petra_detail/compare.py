"""Compare silhouette continuity and architectural edges in the held-out plaza view."""

import argparse
import json
from pathlib import Path
from hashlib import sha256
import cv2
import numpy as np
from PIL import Image, ImageDraw


def measure(d):
    ref = cv2.imread(str(d / "reference.jpg"))
    paths = [d / p / "eval-render-00004.png" for p in ["old", "new"]]
    scans = [cv2.imread(str(p)) for p in paths]
    regions = {
        "upper_architecture": [
            [275, 378],
            [346, 333],
            [435, 345],
            [444, 456],
            [273, 461],
        ],
        "lower_pediment": [
            [270, 479],
            [346, 464],
            [442, 476],
            [453, 489],
            [452, 505],
            [269, 499],
        ],
        "doorway_and_columns": [[276, 516], [444, 518], [450, 628], [276, 610]],
    }

    def edges(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(cv2.createCLAHE(2.3, (10, 10)).apply(gray), 60, 140) > 0

    src = edges(ref)
    out = {}
    for label, im in zip(["previous", "candidate"], scans):
        edge = edges(im)
        dist = cv2.distanceTransform((~edge).astype("uint8"), cv2.DIST_L2, 5)
        coverage = im.max(2) > 12
        out[label] = {}
        for name, coords in regions.items():
            mask = np.zeros(ref.shape[:2], "uint8")
            cv2.fillPoly(mask, [np.array(coords, "i")], 1)
            m = mask > 0
            out[label][name] = dict(
                pixels=int(m.sum()),
                covered_fraction=float(coverage[m].mean()),
                photo_edge_recall_within_3px=float((dist[m & src] <= 3).mean()),
                rgb_mae=float(np.abs(im.astype(float) - ref)[m].mean()),
            )
    (d / "evidence.json").write_text(
        json.dumps(
            dict(
                sha256=sha256((d / "model.sog").read_bytes()).hexdigest(),
                regions=regions,
                results=out,
            ),
            indent=2,
        )
    )
    for tag, images in [
        ("matched", [ref, *scans]),
        (
            "orbit",
            [cv2.imread(str(d / p / "eval-render-00000.png")) for p in ["old", "new"]],
        ),
    ]:
        panel = Image.new("RGB", (400 * len(images), 445), "white")
        draw = ImageDraw.Draw(panel)
        for i, im in enumerate(images):
            if tag == "matched":
                im = im[230:640, 180:540]
            else:
                im = im[:, 140:575]
            pic = Image.fromarray(im[:, :, ::-1])
            pic.thumbnail((400, 420))
            panel.paste(pic, (400 * i + (400 - pic.width) // 2, 0))
            draw.text(
                (400 * i + 8, 422),
                (
                    [
                        "Independent plaza photograph · Google",
                        "Previous catalog splat",
                        "Joseph Azzam survey splat",
                    ]
                    if tag == "matched"
                    else ["Previous catalog splat", "Joseph Azzam survey splat"]
                )[i],
                fill="black",
            )
        panel.save(d / (tag + ".jpg"), quality=94)
    img = Image.open(d / "new/eval-render-00000.png").convert("RGB")
    img = img.crop(img.getbbox())
    img.thumbnail((390, 290))
    o = Image.new("RGB", (400, 300))
    o.paste(img, ((400 - img.width) // 2, (300 - img.height) // 2))
    o.save(d / "thumbnail.webp", quality=94)
    print(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    measure(p.parse_args().directory)
