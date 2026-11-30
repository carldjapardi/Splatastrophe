from pathlib import Path
import cv2, numpy as np


def view(im, frac, pitch, field=78, width=1400, height=1280):
    fx = width / 2 / np.tan(np.deg2rad(field / 2))
    yy, xx = np.indices((height, width), dtype=np.float32)
    x = (xx - width / 2) / fx
    y = -(yy - height / 2) / fx
    ph = np.deg2rad(pitch)
    theta = np.arctan2(x, np.cos(ph) - y * np.sin(ph)) + frac * 2 * np.pi
    phi = np.arctan2(
        y * np.cos(ph) + np.sin(ph), np.hypot(x, np.cos(ph) - y * np.sin(ph))
    )
    uv = theta / (2 * np.pi) % 1 * im.shape[1]
    vv = (0.5 - phi / np.pi) * im.shape[0]
    return cv2.remap(
        im, uv.astype("f"), vv.astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    ), fx


for scene, fa in [
    ("petra", [0.533, 0.113, 0.118, 0.617, 0.14]),
    ("rome", [0.312, 0.225, 0.815, 0.792]),
]:
    target = Path(scene + "-photos")
    target.mkdir(exist_ok=True)
    for i, f in enumerate(fa):
        im = cv2.imread(str(Path(scene + "-high") / f"pano_{i:03}.jpg"))
        if im is None:
            continue
        out, fx = view(
            im, f, 22 if scene == "petra" else 16, field=76 if scene == "petra" else 95
        )
        cv2.imwrite(str(target / f"{i}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 96])
