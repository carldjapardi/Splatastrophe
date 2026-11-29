"""Complete the Hall envelope and texture the Reichstag's four-sided architectural proxy."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from experiments.reconstruction.surface_landmarks.survey_landmarks import (
    save,
    sample_image,
)

RNG = np.random.default_rng(121)
DC = 0.28209479177


def load(path):
    rows = PlyData.read(path)["vertex"]
    pos = np.column_stack([rows[k] for k in "xyz"])
    normal = Rotation.from_quat(
        np.column_stack([rows[f"rot_{i}"] for i in range(4)]), scalar_first=True
    ).apply([0, 0, 1])
    rgb = np.clip(
        0.5 + DC * np.column_stack([rows[f"f_dc_{i}"] for i in range(3)]), 0, 1
    )
    return pos, normal, rgb


def north_roof_color(photo, along, altitude):
    # Rectify the visible north roof between its surveyed-model eave and ridge.
    levels = [0.322, 0.472]
    left, right = [
        np.interp(altitude, levels, edge) for edge in ([113, 252], [540, 383])
    ]
    center_y = np.interp(altitude, levels, [297, 198])
    # The outer tips turn up on this elevation. The north camera looks south.
    u = (1 - along) * 0.5
    px = left + (right - left) * u
    py = center_y - 32 * abs(along) ** 3 * np.clip((0.472 - altitude) / 0.150, 0, 1)
    # Hand-traced contiguous slate between the cherry branches in the original.
    mask = np.zeros((525, 700), np.uint8)
    outline = [
        [145, 283],
        [155, 260],
        [246, 208],
        [257, 201],
        [380, 201],
        [399, 219],
        [404, 232],
        [436, 241],
        [450, 255],
        [466, 275],
        [470, 291],
        [205, 292],
        [197, 286],
        [168, 289],
    ]
    cv2.fillPoly(mask, [np.asarray(outline, np.int32)], 1)
    keep = mask[np.rint(py).astype(int), np.rint(px).astype(int)].astype(bool)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    feather = np.minimum(
        1, distance[np.rint(py[keep]).astype(int), np.rint(px[keep]).astype(int)] / 16
    )
    return keep, feather[:, None], sample_image(photo, np.c_[px[keep], py[keep]], 700)


def nara(root, out, north_photo=None):
    p, n, c = load(root / "nara-seed.ply")
    p[:, :2] -= [-0.060, 0.157]
    # Major roof/wall breaks come from quantiles of the scanned south elevation.
    # The rear and side hips are inferred from the ridge and eaves. The south
    # entrance gable is retained only on its observed elevation.
    rings = np.array(
        [
            [0.018, 0.295, 0.245],
            [0.031, 0.30, 0.249],
            [0.037, 0.281, 0.236],
            [0.147, 0.281, 0.236],
            [0.158, 0.292, 0.248],
            [0.171, 0.345, 0.309],
            [0.181, 0.345, 0.309],
            [0.201, 0.312, 0.276],
            [0.233, 0.235, 0.177],
            [0.246, 0.222, 0.170],
            [0.293, 0.222, 0.170],
            [0.301, 0.248, 0.193],
            [0.315, 0.285, 0.234],
            [0.322, 0.282, 0.232],
            [0.345, 0.252, 0.195],
            [0.375, 0.211, 0.141],
            [0.409, 0.175, 0.084],
            [0.447, 0.131, 0.037],
            [0.472, 0.103, 0.007],
            [0.485, 0.103, 0.005],
        ]
    )
    tree = cKDTree(p)
    width = np.interp(p[:, 2], rings[:, 0], rings[:, 1])
    dep = np.interp(p[:, 2], rings[:, 0], rings[:, 2])
    keep = (
        (np.abs(p[:, 0]) < width + 0.038)
        & (p[:, 1] < 0.026)
        & (p[:, 1] > -dep - 0.073)
        & (p[:, 2] > 0.018)
    )
    # Retain the observed entrance gable where it projects beyond the lower roof.
    keep |= (
        (abs(p[:, 0]) < 0.089)
        & (p[:, 1] < -0.245)
        & (p[:, 1] > -0.34)
        & (p[:, 2] > 0.155)
        & (p[:, 2] < 0.255)
    )
    pts = [p[keep]]
    ns = [n[keep]]
    cols = [c[keep]]
    photographed = 0
    for first, second in zip(rings[:-1], rings[1:]):
        z0, w0, d0 = first
        z1, w1, d1 = second
        for face in range(4):
            wall = face % 2 == 0
            span = w0 + w1 if wall else d0 + d1
            run = d1 - d0 if wall else w1 - w0
            amount = max(700, int(span * np.hypot(z1 - z0, run) * 680000))
            s = RNG.random(amount)
            t = RNG.random(amount)
            w = w0 + (w1 - w0) * t
            d = d0 + (d1 - d0) * t
            along = (s * 2 - 1) * (w if wall else d)
            sign = 1 if face >= 2 else -1
            x = along if wall else sign * w
            y = sign * d if wall else along
            z = z0 + (z1 - z0) * t
            roof = abs(run) > 0.009 and z0 > 0.151
            # Observed rectangular hips rise toward the corner tips.
            if roof:
                z += 0.012 * abs(2 * s - 1) ** 5
            pp = np.column_stack((x, y, z))
            # Transfer texture from measured south surfaces at the same course.
            sample_x = along if wall else (s * 2 - 1) * w
            shadow = np.c_[sample_x, -d, z]
            dist, ids = tree.query(shadow, k=3, workers=2)
            color = c[ids].mean(1)
            if face == 2 and 0.038 <= z0 < 0.148:
                # Visible timber and plaster between trees on the north elevation.
                uv = np.c_[386 + ((s * 8) % 1) * 51, 347 - (z - 0.038) / 0.110 * 21]
                actual = sample_image(root / "temple-rear-ref.jpg", uv, 787)
                color = 0.80 * actual + 0.20 * color
            if north_photo is not None and face == 2 and 0.322 <= z0 < 0.472:
                clear, feather, actual = north_roof_color(
                    north_photo, x / w, z0 + (z1 - z0) * t
                )
                color[clear] += feather * (actual - color[clear])
                photographed += int(clear.sum())
            if face == 0:
                # Expose the measured gable. Fill only unsupported south samples.
                valid = tree.query(pp, workers=2)[0] > 0.0026
            else:
                valid = np.ones(amount, bool)
            norm = np.zeros((amount, 3))
            norm[:, 1 if wall else 0] = sign * (z1 - z0)
            norm[:, 2] = -run
            norm /= np.linalg.norm(norm, axis=1)[:, None]
            pts.append(pp[valid])
            ns.append(norm[valid])
            cols.append(color[valid])
    if north_photo is not None:
        print("North roof photograph samples:", photographed)
    pts = np.vstack(pts)
    save(out, pts, np.vstack(ns), np.vstack(cols), 0.00118, 0.36)


def reich(root, out):
    p, n, c = load(root / "reich-seed.ply")
    # Remove the proxy's adjacent detached apron at the side of the grounds.
    keep = (p[:, 0] > -0.31) | (p[:, 2] > 0.07)
    p, n, c = p[keep], n[keep], c[keep]
    # The complete proxy's glass cupola sits higher than the photographed outline.
    # Fit only that central feature, leaving the surrounding corner towers intact.
    dome = (abs(p[:, 1]) < 0.16) & (abs(p[:, 0] - 0.08) < 0.19) & (p[:, 2] > 0.205)
    p[dome, 2] = 0.205 + 0.62 * (p[dome, 2] - 0.205)
    # Keep banks of windows and columns coherent across each planar facade.
    # Combined survey/model coordinates put the west portico on the -X side.
    for side in [-1, 1]:
        yy = -side * p[:, 1]
        facade = (p[:, 0] < -0.14) if side < 0 else (p[:, 0] > 0.32)
        if side < 0:
            u = np.interp(
                yy,
                [-0.5, -0.39, -0.35, -0.139, 0.139, 0.35, 0.39, 0.5],
                [92, 179, 194, 333, 493, 623, 643, 731],
            )
            # Separate the portico, wings and projecting corner towers to preserve
            # their distinct projected heights and window rows in the panorama.
            top = np.interp(
                abs(yy),
                [0, 0.135, 0.17, 0.34, 0.375, 0.49],
                [164, 197, 197, 197, 131, 131],
            )
            roof = np.interp(
                abs(yy),
                [0, 0.135, 0.17, 0.34, 0.375, 0.49],
                [0.26, 0.202, 0.203, 0.203, 0.304, 0.305],
            )
            v = 327 - (327 - top) * p[:, 2] / roof
            photo = sample_image(root / "reich-nagel-ref.jpg", np.c_[u, v], 820)
            safe = (
                (v >= top - 3) & (v < 325) & (photo[:, 2] < photo[:, 0] * 1.20 + 0.05)
            )
            take = facade & safe
            c[take] = 0.92 * photo[take] + 0.08 * c[take]
        else:
            # Perspective-rectified masonry bays from the actual east elevation.
            # Outer turrets use the photographed turret; the rear bay order is inferred.
            outer = abs(yy) > 0.35
            u = np.where(outer, 184 + (yy * 10 % 1) * 106, 393 + (yy * 7 % 1) * 95)
            v = np.where(outer, 458 - p[:, 2] * 1170, 445 - p[:, 2] * 695)
            photo = sample_image(root / "reich-east-ref.jpg", np.c_[u, v], 820)
            take = facade & (p[:, 2] > 0.02) & (v > 95) & (v < 455)
            c[take] = 0.70 * photo[take] + 0.30 * c[take]
    # On the glazed cupola, carry the photographed rib courses around the dome.
    phi = np.arctan2(p[dome, 1], p[dome, 0] - 0.07)
    zd = p[dome, 2]
    v = 168 - 62 * np.clip((zd - 0.219) / 0.09, 0, 1)
    width = 67 * np.sqrt(np.clip((v - 105) / 63, 0.01, 1))
    u = 408 + np.sin(phi) * width * 0.90
    glass = sample_image(root / "reich-nagel-ref.jpg", np.c_[u, v], 820)
    c[dome] = 0.8 * glass + 0.2 * c[dome]
    save(out, p, n, c, 0.00116, 0.26)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=["nara", "reich"])
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--north-photo", type=Path)
    a = ap.parse_args()
    if a.scene == "nara":
        nara(a.root, a.output, a.north_photo)
    elif a.north_photo is not None:
        ap.error("--north-photo applies to nara")
    else:
        reich(a.root, a.output)
