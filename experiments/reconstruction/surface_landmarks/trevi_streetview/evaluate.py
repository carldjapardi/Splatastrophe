"""Measure held-out feature and color placement from the north Via Poli camera."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera import grid, pixels, sample, toworld


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--north", required=True, type=Path)
    args = parser.parse_args()
    # Center of each dark architectural aperture in photo-only south registration (left)
    # and in independently mapped northern panorama (right); 769×601 rectified coordinate systems.
    rows = [
        ("attic2", [237, 149], [119, 151]),
        ("attic3", [359, 151], [234, 148]),
        ("attic4", [483, 152], [357, 141]),
        ("attic5", [602, 155], [478, 135]),
        ("attic6", [697, 158], [581, 129]),
        ("main2", [218, 341], [140, 341]),
        ("main3", [352, 345], [268, 335]),
        ("main4", [480, 347], [401, 326]),
        ("main5", [608, 347], [528, 316]),
        ("main6", [705, 345], [640, 311]),
        ("ground1", [68, 497], [20, 506]),
        ("ground2", [207, 494], [165, 498]),
        ("ground3", [342, 494], [300, 491]),
        ("door", [478, 516], [452, 502]),
        ("ground5", [612, 493], [580, 476]),
        ("ground6", [711, 494], [696, 470]),
        ("vent1", [48, 576], [30, 589]),
        ("vent2", [194, 574], [176, 580]),
        ("vent3", [340, 575], [319, 569]),
    ]
    # Northern image individually resected on seven features; twelve distinct centers withheld.
    train_names = {"attic2", "attic6", "main3", "main5", "ground1", "door", "vent3"}
    train = np.array([r[0] in train_names for r in rows])
    src = np.array([r[1] for r in rows])
    target = np.array([r[2] for r in rows])
    prior = np.array(json.loads(Path(__file__).with_name("north-cam.json").read_text()))
    world = toworld(src, 769, 601)
    north_targets = pixels(toworld(target, 769, 601), prior)
    lo = [prior[0] - 30, -0.25, -0.25, 19, 0.9, 0.8]
    hi = [prior[0] + 30, 0.25, 0.25, 34, 9, 5.5]

    def err(v):
        z = pixels(world[train], v) - north_targets[train]
        z[:, 0] = (z[:, 0] + 600) % 1200 - 600
        return z.ravel()

    cam = least_squares(
        err, prior, bounds=(lo, hi), loss="soft_l1", f_scale=1, max_nfev=2000
    ).x
    dv = pixels(world, cam) - north_targets
    dv[:, 0] = (dv[:, 0] + 600) % 1200 - 600
    im = cv2.imread(str(args.north))
    if im is None:
        parser.error("The north panorama must be a readable image.")
    pix = np.linalg.norm(dv, axis=1) * im.shape[1] / 1200
    out = sample(im, cam, grid(769, 601), (601, 769))
    cv2.imwrite("north-anchors-localized.jpg", out)
    ref = cv2.resize(cv2.imread("registered-source.jpg"), (769, 601))
    mask = (
        cv2.resize(
            cv2.imread("source-mask.png", 0),
            (769, 601),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )
    gg = grid(769, 601)
    rr = gg - cam[3:]
    incidence = (abs(rr[:, 1]) / np.linalg.norm(rr, axis=1)).reshape(601, 769)
    Y, X = np.indices((601, 769))
    active = (incidence > 0.42) & mask & ((X // 75 + 2 * (Y // 65)) % 4 == 0)
    for idx in np.flatnonzero(train):
        active &= (X - src[idx, 0]) ** 2 + (Y - src[idx, 1]) ** 2 > 30**2
    neutral = np.array([0.59, 0.65, 0.68]) * 0.84 * 255

    def mae(v):
        return float(np.abs(v.astype(float) - out)[active].mean())

    data = {
        "calibration": [r[0] for r, t in zip(rows, train) if t],
        "heldout": [r[0] for r, t in zip(rows, train) if not t],
        "anchor_residuals_4096px": dict(zip((r[0] for r in rows), np.round(pix, 2))),
        "median_heldout_px": float(np.median(pix[~train])),
        "p90_heldout_px": float(np.percentile(pix[~train], 90)),
        "photometric_sample_pixels": int(active.sum()),
        "mae_old_cartographic": mae(np.broadcast_to(neutral, out.shape)),
        "mae_new_photography": mae(ref),
        "grayscale_holdout_correlation": float(
            np.corrcoef(
                cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)[active],
                cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)[active],
            )[0, 1]
        ),
        "source_resolution": f"{im.shape[1]}×{im.shape[0]}",
        "params": cam.tolist(),
    }
    print(json.dumps(data, indent=2))
    Path("anchor-results.json").write_text(json.dumps(data, indent=2) + "\n")
    cv2.imwrite("anchor-validation-mask.png", active.astype("uint8") * 255)


if __name__ == "__main__":
    main()
