"""Apply measured Street View detail patches to the original SOG color codebook."""

import copy, cv2, hashlib
from sog import OUT, get, decode
from pathlib import Path
from PIL import Image
import io, json, zipfile
import numpy as np

PHOTO = Path("/tmp/photo-catalog")
WEIGHTS = np.array([0.2126, 0.7152, 0.0722])


def source(name, i):
    d = PHOTO / name
    c = json.loads((d / f"v{i:02}.json").read_text())
    assert c["camera"]["copyright"] == "From the Owner, Photo by: Google"
    return np.array(Image.open(d / f"v{i:02}.jpg").convert("RGB")) / 255, c


def bilinear(im, uv):
    x, y = uv.T
    xx = np.floor(x).astype(int).clip(0, im.shape[1] - 2)
    yy = np.floor(y).astype(int).clip(0, im.shape[0] - 2)
    dx = (x - xx).clip(0, 1)[:, None]
    dy = (y - yy).clip(0, 1)[:, None]
    return (1 - dy) * ((1 - dx) * im[yy, xx] + dx * im[yy, xx + 1]) + dy * (
        (1 - dx) * im[yy + 1, xx] + dx * im[yy + 1, xx + 1]
    )


def patch(p, rgb, name):
    x, y, z = p.T
    if name == "sather-tower":
        im, c = source(name, 3)
        # North elevation: y is the outward normal; the rightward survey tangent is -x.
        # Register the north belfry cap, arch springing, clock dial, and granite shaft.
        mask = (y > 0) & (y > abs(x) * 1.01) & (z > 0.33) & (z < 0.782)
        ids = np.flatnonzero(mask)
        f = (-x[ids] / y[ids] + 1) / 2
        heights = [0.33, 0.50, 0.618, 0.656, 0.685, 0.764, 0.782]
        ends = np.array(
            [
                [[368, 504], [410, 505]],
                [[367, 448], [404, 449]],
                [[367, 408], [399, 412]],
                [[367, 397], [399, 401]],
                [[367, 391], [398, 394]],
                [[366, 370], [395, 373]],
                [[366, 366], [395, 369]],
            ]
        )
        left = np.stack(
            [np.interp(z[ids], heights, ends[:, 0, j]) for j in range(2)], 1
        )
        right = np.stack(
            [np.interp(z[ids], heights, ends[:, 1, j]) for j in range(2)], 1
        )
        uv = left + f[:, None] * (right - left)
        used = bilinear(im, uv)
        # Resolve the underexposed north face while preserving high-frequency prior detail.
        l0 = rgb[ids] @ WEIGHTS
        l1 = used @ WEIGHTS
        fade = np.minimum.reduce(
            [
                np.clip((z[ids] - 0.33) / 0.12, 0, 1),
                np.clip((0.782 - z[ids]) / 0.025, 0, 1),
                np.clip(np.minimum(f, 1 - f) / 0.10, 0, 1),
            ]
        )
        weight = 0.73 * fade
        valid = (used[:, 2] - used[:, 0] < 0.19) & (used[:, 1] - used[:, 0] < 0.16)
        # Both photographs record different times: estimate only coarse north-face illumination.
        # A symmetric local exposure adjustment retains the existing hands and belfry silhouettes.
        reference = bilinear(cv2.GaussianBlur(im, (0, 0), 5.0), uv) @ WEIGHTS
        bands = np.ceil(z[ids] * 70).astype(int)
        baseline = np.zeros(len(ids))
        for h in np.unique(bands):
            near = abs(bands - h) < 3
            baseline[bands == h] = np.median(l0[near])
        delta = np.clip(reference - baseline, -0.18, 0.40)
        dest = rgb[ids] + weight[:, None] * delta[:, None]
        roi = "north clock, three belfry arches and upper granite shaft"
    elif name == "eiffel-tower":
        im, c = source(name, 3)
        outer = np.interp(z, [0.165, 0.17, 0.175, 0.179], [0.116, 0.117, 0.123, 0.128])
        mask = (
            (z >= 0.165) & (z <= 0.1785) & (abs(y - outer) < 0.0055) & (abs(x) < 0.121)
        )
        ids = np.flatnonzero(mask)
        u = np.clip((0.125 - x[ids]) / 0.25, 0, 1)
        v = np.clip((0.1785 - z[ids]) / 0.0135, 0, 1)
        H = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]),
            np.float32([[310, 460], [506, 495], [505, 509], [306, 478]]),
        )
        w = np.stack([u, v, np.ones(len(u))], 1) @ H.T
        uv = w[:, :2] / w[:, 2:]
        used = bilinear(im, uv)
        l0 = rgb[ids] @ WEIGHTS
        l1 = used @ WEIGHTS
        valid = (used[:, 2] < used[:, 0] * 1.2) & (used[:, 1] < used[:, 0] * 1.15)
        # Backlit station. Use local luminance contrast for the repeating rectangular panels.
        target = np.clip(
            (l1 - np.median(l1[valid])) * 0.84 + np.median(l0[valid]), 0, 1
        )
        fade = np.minimum.reduce(
            [
                np.clip(np.minimum(u, 1 - u) / 0.035, 0, 1),
                np.clip(np.minimum(v, 1 - v) / 0.10, 0, 1),
            ]
        )
        weight = 0.82 * fade
        dest = rgb[ids] + weight[:, None] * (target - l0)[:, None]
        l1 = target
        roi = "northwest first observation deck, rectangular lower frieze"
    else:
        im, c = source(name, 0)
        # Survey-frame clock beside the three-light upper window and recessed memorial panel.
        # Determine the clock plane from the top-shaft cross-section, with tangent toward the slit-window side.
        a = np.deg2rad(-29)
        n = np.array([np.cos(a), np.sin(a)])
        t = np.array([-n[1], n[0]])
        depth = p[:, :2] @ n
        u = (p[:, :2] @ t + 0.0027) / 0.0419
        v = (z - 0.6798) / 0.0418
        r = np.hypot(u, v)
        mask = (depth > 0.066) & (r > 0.51) & (r < 1.00)
        ids = np.flatnonzero(mask)
        # Observed black perimeter at grayscale 85 fits a 29.8 by 55.9-pixel ellipse.
        theta = np.deg2rad(22.35)
        rot = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        sq = rot @ np.diag([14.9, 27.93]) @ rot.T
        up = np.array([-0.69, -0.724])
        phase = np.linalg.solve(sq, up)
        phase /= np.linalg.norm(phase)
        lateral = np.array([-phase[1], phase[0]])
        uv = (
            np.array([682.10, 162.55])
            + u[ids, None] * (sq @ lateral)
            + v[ids, None] * (sq @ phase)
        )
        used = bilinear(im, uv)
        l0 = rgb[ids] @ WEIGHTS
        l1 = used @ WEIGHTS
        # Preserve original clock hands. Suppress survey speckle on the dark perimeter and hour panels only.
        valid = used.mean(1) < 0.62
        fade = np.minimum(
            np.clip((r[ids] - 0.51) / 0.12, 0, 1), np.clip((1 - r[ids]) / 0.09, 0, 1)
        )
        weight = 0.48 * fade
        dest = rgb[ids] + weight[:, None] * (used - rgb[ids])
        roi = "diagonal survey-face clock, numeral ring; central hands retained"
    return ids[valid], dest[valid], l0[valid], l1[valid], c, roi


def build(name):
    path = get(name)
    arch, p, raw, ids, rgb, tab = decode(path)
    selected, target, l0, l1, c, roi = patch(p, rgb, name)
    origids = ids[selected].copy()
    ids[selected] = np.searchsorted((tab[:-1] + tab[1:]) / 2, target).astype("uint8")
    rgb2 = tab[ids]
    changed = np.any(origids != ids[selected], axis=1)
    b = io.BytesIO()
    Image.fromarray(raw).save(b, format="WEBP", lossless=True, exact=True, method=4)
    d = OUT / name
    d.mkdir(exist_ok=True)
    asset = d / "model.sog"
    with zipfile.ZipFile(asset, "w") as q:
        for entry in arch.infolist():
            q.writestr(
                copy.copy(entry),
                b.getvalue() if entry.filename == "sh0.webp" else arch.read(entry),
            )
    with zipfile.ZipFile(asset) as q:
        assert all(q.read(k) == arch.read(k) for k in q.namelist() if k != "sh0.webp")
        assert np.array_equal(np.array(Image.open(io.BytesIO(q.read("sh0.webp")))), raw)
    rec = dict(
        scene=name,
        source_asset=path.name,
        sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
        selected=len(selected),
        changed=int(changed.sum()),
        total=len(p),
        region=roi,
        photograph=c,
        calibration_photo_luminance_mae_before=float(abs(l0 - l1).mean() * 255),
        calibration_photo_luminance_mae_after=float(
            abs(rgb2[selected] @ WEIGHTS - l1).mean() * 255
        ),
    )
    (d / "sources.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(rec)


if __name__ == "__main__":
    for s in ["sather-tower", "eiffel-tower", "montreal-clock-tower"]:
        build(s)
