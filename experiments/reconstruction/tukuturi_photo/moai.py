import json, cv2, numpy as np, sys
import os
from pathlib import Path
from plyfile import PlyData, PlyElement
from scipy.optimize import minimize
from scipy.ndimage import distance_transform_edt, minimum_filter

SOURCES = Path(os.environ["TUKUTURI_PHOTOS"])
POLYS = {
    "t0": [
        (10, 399),
        (26, 348),
        (48, 315),
        (73, 299),
        (91, 279),
        (96, 254),
        (90, 238),
        (80, 225),
        (75, 209),
        (74, 131),
        (81, 112),
        (101, 85),
        (127, 70),
        (155, 61),
        (175, 57),
        (201, 62),
        (220, 70),
        (245, 86),
        (260, 108),
        (267, 130),
        (269, 150),
        (283, 163),
        (289, 181),
        (289, 205),
        (296, 227),
        (298, 253),
        (289, 266),
        (276, 275),
        (274, 289),
        (285, 312),
        (295, 343),
        (299, 399),
    ],
    "t1": [
        (175, 282),
        (173, 240),
        (175, 202),
        (184, 185),
        (199, 176),
        (209, 172),
        (206, 154),
        (202, 146),
        (203, 111),
        (211, 87),
        (224, 72),
        (240, 62),
        (260, 52),
        (281, 55),
        (296, 65),
        (305, 84),
        (311, 104),
        (315, 146),
        (311, 171),
        (322, 181),
        (332, 205),
        (328, 235),
        (325, 251),
        (324, 289),
        (324, 352),
        (315, 374),
        (297, 387),
        (268, 392),
        (235, 386),
        (207, 377),
        (190, 363),
        (185, 345),
        (183, 312),
    ],
    "t2": [
        (276, 311),
        (277, 227),
        (282, 209),
        (293, 200),
        (308, 188),
        (316, 177),
        (315, 161),
        (307, 145),
        (306, 108),
        (312, 92),
        (326, 78),
        (344, 72),
        (362, 69),
        (385, 76),
        (398, 86),
        (406, 105),
        (410, 122),
        (417, 131),
        (420, 162),
        (423, 174),
        (420, 186),
        (407, 200),
        (409, 219),
        (415, 238),
        (418, 264),
        (418, 285),
        (428, 300),
        (445, 315),
        (450, 335),
        (445, 354),
        (418, 376),
        (396, 383),
        (359, 375),
        (329, 363),
        (306, 349),
        (288, 336),
    ],
    "1": [
        (53, 367),
        (52, 302),
        (57, 277),
        (68, 259),
        (88, 244),
        (108, 232),
        (117, 223),
        (120, 210),
        (117, 194),
        (106, 182),
        (101, 165),
        (101, 101),
        (108, 80),
        (128, 58),
        (146, 46),
        (170, 34),
        (189, 32),
        (216, 39),
        (242, 52),
        (260, 75),
        (268, 101),
        (276, 120),
        (293, 145),
        (298, 163),
        (304, 185),
        (305, 208),
        (300, 224),
        (284, 242),
        (274, 249),
        (278, 268),
        (289, 292),
        (293, 320),
        (294, 365),
        (295, 406),
        (308, 422),
        (325, 434),
        (339, 454),
        (341, 473),
        (334, 498),
        (334, 544),
        (327, 561),
        (301, 574),
        (262, 573),
        (208, 566),
        (163, 559),
        (111, 539),
        (85, 516),
        (75, 494),
        (68, 454),
        (57, 408),
    ],
}
FENCE = [
    [
        (270, 306),
        (280, 309),
        (422, 351),
        (430, 351),
        (450, 341),
        (452, 351),
        (429, 362),
        (414, 361),
        (270, 318),
    ],
    [(271, 350), (339, 373), (398, 400), (383, 400), (270, 359)],
    [(416, 355), (433, 357), (431, 401), (416, 401)],
]
raw = PlyData.read(os.environ["TUKUTURI_SCAN"])["vertex"].data
P = np.stack([raw[k] for k in "xyz"], 1)
q = np.stack([raw[f"rot_{i}"] for i in range(4)], 1)
w, x, y, z = q.T
N = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
imgs = {}
masks = {}
fit_masks = {}
for k, poly in POLYS.items():
    img = cv2.imread(str(SOURCES / f"{k}.jpg"))
    h, w = img.shape[:2]
    ratio = min(600 / w, 600 / h)
    img = cv2.resize(img, (round(w * ratio), round(h * ratio)))
    imgs[k] = img[:, :, ::-1].copy()
    h, w = img.shape[:2]
    m = np.zeros((h, w), "uint8")
    cv2.fillPoly(m, [np.array(poly, "i")], 1)
    fit_masks[k] = m.copy()
    if k == "t2":
        for p in FENCE:
            cv2.fillPoly(m, [np.array(p, "i")], 0)
    masks[k] = m


def project(points, v):
    yaw, pitch, dist, focus, cx, cy, roll = v
    eye = np.array(
        [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]
    ) * dist + [0, 0, 1.5]
    fw = ([0, 0, 1.5] - eye) / dist
    ri = np.cross(fw, [0, 0, 1.0])
    ri /= np.linalg.norm(ri)
    do = np.cross(fw, ri)
    r = np.stack(
        [
            np.cos(roll) * ri + np.sin(roll) * do,
            np.cos(roll) * do - np.sin(roll) * ri,
            fw,
        ]
    )
    f = dist * focus
    cam = (points - eye) @ r.T
    return cam[:, :2] / np.maximum(cam[:, 2:], 0.001) * f + [cx, cy], cam[:, 2], eye


INIT = {
    "t0": [226, -4, 5, 220, 160, 368, 0],
    "t1": [260, 7, 6, 110, 254, 219, 0],
    "t2": [190, 1, 6.0, 109, 363, 227, 0],
    "1": [175, 3, 6, 179, 193, 304, 0],
}


def pose(k):
    m = cv2.resize(fit_masks[k], None, fx=0.4, fy=0.4, interpolation=cv2.INTER_NEAREST)
    h, w = m.shape
    p = P[::27]
    initial = np.array(INIT[k], float)
    initial[:2] = np.deg2rad(initial[:2])
    lo = initial - np.array([1.0, 0.5, 2.0, initial[3] * 0.38, 45, 66, 0.10])
    hi = initial + np.array([1.0, 0.5, 8.0, initial[3] * 0.45, 45, 66, 0.10])

    def cost(v):
        uv, _, _ = project(p, v)
        ij = np.rint(uv * 0.4).astype("i")
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        a = np.zeros((h, w), "uint8")
        a[ij[ok, 1], ij[ok, 0]] = 1
        a = cv2.morphologyEx(
            cv2.dilate(a, np.ones((2, 2), "uint8")),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), "uint8"),
        )
        iou = (a & m).sum() / max(1, (a | m).sum())
        return (
            1 - iou + 0.0015 * abs(v[2] - initial[2]) + 0.006 * abs(v[0] - initial[0])
        )

    best = None
    for start in [0, -0.32, 0.32]:
        x0 = initial.copy()
        x0[0] += start
        res = minimize(
            cost,
            x0,
            method="Powell",
            bounds=list(zip(lo, hi)),
            options=dict(maxiter=18, ftol=0.00003, xtol=0.00032),
        )
        if best is None or res.fun < best.fun:
            best = res
    return best.x, 1 - best.fun


def idx_map(v, shape):
    uv, dep, eye = project(P, v)
    ij = np.rint(uv).astype("i")
    h, w = shape
    keep = (
        (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h) & (dep > 0)
    )
    ii = np.flatnonzero(keep)
    order = ii[np.argsort(dep[ii])[::-1]]
    idx = np.full((h, w), -1, "i")
    idx[ij[order, 1], ij[order, 0]] = order
    dis, src = distance_transform_edt(idx < 0, return_indices=True)
    return idx[src[0], src[1]], dis, ij, dep, eye


if __name__ == "__main__":
    poses = {}
    for k in POLYS:
        v, iou = pose(k)
        poses[k] = dict(parameters=v.tolist(), score=iou)
        print(k, v, iou, flush=True)
    Path("poses.json").write_text(json.dumps(poses, indent=2))
