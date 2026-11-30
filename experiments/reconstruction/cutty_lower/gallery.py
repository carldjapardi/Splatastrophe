"""Pose and mask gallery photographs of the actual drydocked vessel."""

from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from lines import grid, keel_z, CENTER_Y

# All coordinates below are in the published crop at a 640x600 fit limit.
# Roman draft marks at the center of a numeral correspond to its marked foot.
PHOTOS = {
    27909283: dict(
        eye=[40.0, 0.0, 5.8],
        target=[28.0, 0.0, 3.5],
        focal=530.0,
        width=400,
        height=600,
        ticks=[
            (22, 191, 70),
            (20, 191, 120),
            (18, 191, 170),
            (16, 191, 225),
            (14, 191, 277),
            (12, 191, 326),
        ],
        side=0,
        mask=[
            (150, 0),
            (234, 0),
            (254, 87),
            (282, 169),
            (294, 205),
            (280, 204),
            (290, 239),
            (280, 277),
            (254, 325),
            (221, 368),
            (207, 422),
            (199, 551),
            (182, 551),
            (178, 410),
            (164, 361),
            (123, 327),
            (111, 308),
            (112, 270),
            (110, 231),
            (104, 198),
            (107, 139),
            (129, 91),
        ],
        contours=[
            (239, 9),
            (255, 92),
            (278, 157),
            (289, 246),
            (268, 296),
            (236, 343),
            (209, 392),
            (201, 538),
            (182, 549),
            (169, 369),
            (130, 333),
            (106, 292),
            (102, 255),
            (103, 203),
            (119, 110),
            (145, 20),
        ],
    ),
    113760333: dict(
        eye=[36.0, -6.8, 7.6],
        target=[28.0, 0.0, 4.5],
        focal=555.0,
        width=634,
        height=600,
        ticks=[
            (22, 288, 139),
            (20, 290, 187),
            (18, 292, 233),
            (16, 292, 279),
            (14, 292, 323),
            (12, 292, 366),
            (10, 292, 409),
        ],
        side=-1,
        mask=[
            (2, 221),
            (55, 198),
            (346, 84),
            (341, 151),
            (336, 197),
            (327, 241),
            (314, 334),
            (304, 402),
            (292, 525),
            (237, 529),
            (136, 422),
            (90, 399),
            (27, 391),
            (0, 374),
        ],
        contours=[
            (344, 100),
            (337, 170),
            (327, 255),
            (314, 346),
            (303, 405),
            (292, 500),
            (273, 564),
            (226, 536),
            (181, 488),
            (120, 417),
            (65, 398),
        ],
    ),
    109497889: dict(
        eye=[39.0, 8.0, 4.8],
        target=[24.0, 0.0, 4.0],
        focal=530.0,
        width=640,
        height=360,
        ticks=[
            (18, 106, 6),
            (17, 105, 29),
            (16, 105, 53),
            (15, 104, 76),
            (14, 104, 99),
            (13, 104, 122),
            (12, 104, 144),
            (11, 104, 167),
            (10, 104, 188),
        ],
        side=1,
        mask=[
            (48, 0),
            (249, 0),
            (268, 21),
            (286, 28),
            (296, 31),
            (389, 111),
            (411, 145),
            (407, 153),
            (350, 169),
            (291, 216),
            (147, 352),
            (122, 354),
            (112, 302),
            (96, 201),
            (78, 111),
        ],
        contours=[
            (50, 15),
            (67, 77),
            (83, 150),
            (102, 237),
            (117, 321),
            (131, 358),
            (166, 339),
            (227, 288),
            (279, 238),
            (329, 198),
            (366, 177),
            (407, 158),
        ],
    ),
}
# The other side of the same bow together with a view beneath the keel: keep
# lamp posts, shoring, people, roof reflections and floor outside the polygons.
MASKS = {
    104134135: [
        (0, 0),
        (639, 0),
        (639, 154),
        (553, 218),
        (473, 286),
        (393, 355),
        (324, 425),
        (312, 425),
        (221, 348),
        (128, 276),
        (39, 200),
        (0, 154),
    ],
    104134143: [
        (114, 0),
        (285, 0),
        (285, 39),
        (289, 55),
        (299, 169),
        (303, 184),
        (300, 238),
        (285, 305),
        (257, 347),
        (220, 375),
        (205, 390),
        (192, 370),
        (182, 352),
        (162, 350),
        (141, 330),
        (121, 299),
        (115, 270),
        (110, 223),
        (109, 145),
    ],
}


def camera(eye, yaw, pitch, roll):
    forward = np.array(
        [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]
    )
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    right, down = (
        np.cos(roll) * right + np.sin(roll) * down,
        np.cos(roll) * down - np.sin(roll) * right,
    )
    return np.stack((right, down, forward)), np.asarray(eye)


def project(points, parameters, shape):
    r, c = camera(parameters[:3], *parameters[3:6])
    q = (points - c) @ r.T
    f = np.exp(parameters[6])
    uv = q[:, :2] / np.maximum(q[:, 2:], 0.01) * f + np.array(shape) / 2
    return uv, q[:, 2]


def hull_points():
    g = grid(301, 77)
    x, b, z = g.transpose(2, 0, 1)
    h = (z - keel_z(x)) * 64
    return np.concatenate(
        [
            np.stack([x * 64, sign * b * 64, h], axis=-1).reshape(-1, 3)
            for sign in [-1, 1]
        ]
    )


def fit(record, hull):
    w, h = record["width"], record["height"]
    eye = np.array(record["eye"])
    direction = np.array(record["target"]) - eye
    initial = np.r_[
        eye,
        np.arctan2(direction[1], direction[0]),
        np.arctan2(direction[2], np.linalg.norm(direction[:2])),
        0.0,
        np.log(record["focal"]),
    ]
    ticks = np.array(record["ticks"])
    # Printed draught scales sit just abaft the stem on each bow side. The
    # half-breadth plan determines their position at each numbered height.
    g = grid(601, 121)
    points = []
    for feet, _, _ in ticks:
        z = feet * 0.3048
        step = np.array([0.0, 0.762, 1.524, 3.048, 4.572, 6.096, 9.15])
        v = np.interp(z, step, np.arange(len(step)))
        row = g[min(120, round(v * 20))]
        d = 0.40 if record["side"] else 0.0
        from lines import X_SCALE, X_ORIGIN

        stem_station = np.interp(
            z,
            [0.0, 0.762, 1.524, 3.048, 4.572, 6.096, 6.706, 7.315, 8.0],
            [5744, 5764, 5780, 5815, 5849, 5884, 5903, 5928, 5965],
        )
        x = (stem_station * X_SCALE + X_ORIGIN) * 64 - d
        b = np.interp(x, row[:, 0] * 64, row[:, 1] * 64)
        points.append([x, record["side"] * b, z])
    p = np.array(points)

    def residual(parameters):
        proj, _ = project(p, parameters, (w, h))
        # Profile correspondence: every traced silhouette point must be near a
        # projected surface edge. Border pixels cropped by a photograph do not
        # constrain the full ship or create new hidden surface observations.
        uv, z = project(hull, parameters, (w, h))
        vis = (
            (z > 0.5)
            & (abs(uv[:, 0] - w / 2) < 3 * w)
            & (abs(uv[:, 1] - h / 2) < 3 * h)
        )
        uv = uv[vis]
        if len(uv) > 3:
            outline = cv2.convexHull(uv.astype("f"))[:, 0]
            contour = np.array(record["contours"])
            errors = []
            for a in contour:
                p0 = outline
                d = np.roll(outline, -1, axis=0) - outline
                t = np.clip(
                    np.sum((a - p0) * d, axis=1)
                    / np.maximum(np.sum(d * d, axis=1), 1e-8),
                    0,
                    1,
                )
                errors.append(np.min(np.linalg.norm(p0 + t[:, None] * d - a, axis=1)))
        else:
            errors = [400.0] * len(record["contours"])
        # The ruled draught scale is privileged over the partly occluded contour.
        return np.r_[
            ((proj - ticks[:, 1:]) / 3.0).ravel(),
            np.array(errors) / 10,
            (parameters[:3] - eye) / [3.5, 3.0, 2.0],
            (parameters[3:6] - initial[3:6]) / [0.18, 0.17, 0.09],
            (parameters[6] - initial[6]) / 0.18,
        ]

    lo = initial - np.array([8.0, 7.0, 5.0, 0.55, 0.65, 0.26, 0.65])
    hi = initial + np.array([12.0, 7.0, 5.0, 0.55, 0.65, 0.26, 0.65])

    def ticks_only(parameters):
        uv, _ = project(p, parameters, (w, h))
        return np.r_[
            ((uv - ticks[:, 1:]) / 2.0).ravel(),
            (parameters - initial) / [4, 3, 2, 0.28, 0.25, 0.12, 0.25],
        ]

    warm = least_squares(ticks_only, initial, bounds=(lo, hi), loss="soft_l1")
    res = least_squares(
        residual, warm.x, bounds=(lo, hi), loss="soft_l1", max_nfev=95, diff_step=0.0001
    )
    uv, _ = project(p, res.x, (w, h))
    return res.x, np.linalg.norm(uv - ticks[:, 1:], axis=1)


def read_image(directory, photo_id):
    image = cv2.imread(str(Path(directory) / f"{photo_id}.jpg"))
    if image is None:
        raise FileNotFoundError(photo_id)
    factor = min(640 / image.shape[1], 600 / image.shape[0], 1.0)
    return cv2.resize(
        image, (round(image.shape[1] * factor), round(image.shape[0] * factor))
    )[:, :, ::-1].copy()
