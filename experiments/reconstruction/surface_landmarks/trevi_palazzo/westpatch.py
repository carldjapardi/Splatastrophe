"""Transfer the visible west street frontage using the camera pose from vanishing lines."""

from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..survey_landmarks import save

# Native X runs back from fountain and Y points toward Via Poli. Local below is metres.
f = 24 / 43.2666 * 1200
intr = np.array([[f, 0, 480], [0, f, 360], [0, 0, 1]])
eye = np.array([7.699, 3.428, 1.65])
view = -eye
view /= np.linalg.norm(view)
right = np.cross(view, [0, 0, 1])
right /= np.linalg.norm(right)
R = np.stack([right, np.cross(view, right), view])
horizontal = [
    [(1, 144), (350, 183)],
    [(1, 246), (196, 251)],
    [(1, 292), (215, 292)],
    [(1, 438), (211, 422)],
]
vertical = [
    [(24, 0), (38, 247)],
    [(159, 17), (170, 248)],
    [(354, 65), (355, 197)],
    [(436, 82), (437, 201)],
    [(521, 2), (521, 144)],
]


def error(a):
    rot = Rotation.from_rotvec(a).as_matrix()
    res = []
    for axis, lines in [(0, horizontal), (2, vertical)]:
        v = intr @ rot[:, axis]
        v /= v[2]
        for p, q in lines:
            line = np.cross([*p, 1], v)
            res.append(np.dot(line, [*q, 1]) / np.linalg.norm(line[:2]))
    return res


fit = least_squares(error, Rotation.from_matrix(R).as_rotvec(), loss="soft_l1")
rot = Rotation.from_rotvec(fit.x).as_matrix()
# Register wall–corner foot using street-plane line (0,438)-(211,422)
# and the measured vertical edge at x=521. The GPS fixes the corner identity; handheld camera height 1.65 m sets approximate scale.
anchor = np.array([521, 398.5, 1])
ray = rot.T @ np.linalg.solve(intr, anchor)
cam = -ray * (1.65 / -ray[2])
print(
    "camera metres from anchor",
    cam,
    "parallel-line residuals",
    np.round(error(fit.x), 1),
)
im = cv2.imread("west-original.jpg")
shape = (720, 960)
mask = np.zeros(shape, np.uint8)
polygon = np.array(
    [
        [0, 0],
        [459, 0],
        [459, 62],
        [439, 62],
        [440, 200],
        [335, 193],
        [299, 205],
        [255, 208],
        [243, 216],
        [224, 216],
        [214, 231],
        [211, 415],
        [0, 436],
    ]
)
cv2.fillPoly(mask, [polygon], 255)
# Lower-right is blocked by the vehicle; upper-right camera pole and canopy are omitted.
mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
# Sample evenly on observed plane, not uniformly in perspective pixels.
xx, zz = np.meshgrid(np.arange(0, 15, 0.044), np.arange(0.03, 7.5, 0.044))
world = np.c_[xx.ravel(), np.zeros(xx.size), zz.ravel()]
pr = (world - cam) @ rot.T @ intr.T
uv = pr[:, :2] / pr[:, 2:]
ij = np.rint(uv).astype(int)
good = (
    (pr[:, 2] > 0)
    & (ij[:, 0] >= 0)
    & (ij[:, 0] < 960)
    & (ij[:, 1] >= 0)
    & (ij[:, 1] < 720)
)
idx = np.where(good)[0]
idx = idx[mask[ij[idx, 1], ij[idx, 0]] > 0]
world = world[idx]
uv = uv[idx] * im.shape[1] / 960
colors = cv2.remap(
    im,
    uv[:, 0].astype(np.float32).reshape(-1, 1),
    uv[:, 1].astype(np.float32).reshape(-1, 1),
    cv2.INTER_LINEAR,
).reshape(-1, 3)
pos = world * 0.627 + np.array([7.48, 15.57, 6.10])
save(
    Path("west-patch.ply"),
    pos,
    np.tile([0.0, 1.0, 0.0], (len(pos), 1)),
    colors[:, ::-1] / 255,
    0.026,
)
a = PlyData.read("palazzo.ply")["vertex"].data
b = PlyData.read("west-patch.ply")["vertex"].data
PlyData([PlyElement.describe(np.concatenate([a, b]), "vertex")]).write(
    "palazzo-west.ply"
)
