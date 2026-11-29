"""Rectify a licensed east-elevation photograph onto the Palazzo Poli shell."""

from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from ..survey_landmarks import save

main = cv2.imread("d2b778e9945ca73d.jpg")
ctx = cv2.imread("bc868fc3bea5696b.jpg")
ctx = cv2.resize(ctx, (907, 680))
s = cv2.SIFT_create()
k1, f1 = s.detectAndCompute(main, None)
k2, f2 = s.detectAndCompute(ctx, None)
pairs = cv2.BFMatcher().knnMatch(f1, f2, k=2)
good = [
    m for m, n in pairs if m.distance < 0.78 * n.distance and k2[m.trainIdx].pt[0] < 237
]
a = np.float32([k1[m.queryIdx].pt for m in good])
b = np.float32([k2[m.trainIdx].pt for m in good])
H, ok = cv2.findHomography(a, b, cv2.RANSAC, 2)
print("photo to context", len(good), sum(ok.ravel()), H)


# Geographic eastern frontage length 20.5 m, elevations from city WFS. Pixel axes along street and downward.
# Intersections of the same horizontal mouldings with the street elevation's
# two vertical boundaries. Coordinates are measured in the 950px field image.
def line(a, b):
    return np.cross([*a, 1], [*b, 1])


def crossing(w, v):
    t = np.cross(w, v)
    return t[:2] / t[2]


left = line((147, 177), (41, 608))
right = line((861, 0), (944, 284))
belt = line((112, 340), (882, 78))
lintel = line((112, 410), (776, 239))
src = (
    np.float32(
        [
            crossing(left, belt),
            crossing(right, belt),
            crossing(right, lintel),
            crossing(left, lintel),
        ]
    )
    * main.shape[1]
    / 950
)
dst = np.float32([[0, 219], [512, 219], [512, 279], [0, 279]])
warp = cv2.getPerspectiveTransform(src, dst)
canvas = cv2.warpPerspective(main, warp, (513, 536))
m = np.zeros(main.shape[:2], np.uint8)
ph = (
    np.array(
        [
            [180, 99],
            [332, 0],
            [859, 0],
            [941, 289],
            [949, 346],
            [949, 711],
            [51, 711],
            [42, 609],
            [106, 350],
            [151, 174],
        ]
    )
    * main.shape[1]
    / 950
)
cv2.fillPoly(m, [np.rint(ph).astype("int32")], 255)
usable = cv2.warpPerspective(m, warp, (513, 536)) > 250
usable[:, :8] = False
usable[:, 496:] = False
cv2.imwrite("rectified.jpg", canvas)
cv2.imwrite("rectified-mask.png", usable.astype("uint8") * 255)
yy, xx = np.nonzero(usable[::2, ::2])
xx *= 2
yy *= 2
x = 7.09 + xx / 512 * 12.94
y = -15.82 - 0.018 * (x - 7.09)
z = 19.73 - yy / 535 * 15.53
pos = np.c_[x, y, z]
n = np.tile([0, -1, 0], (len(x), 1))
save(Path("east-patch.ply"), pos, n, canvas[yy, xx, ::-1] / 255, 0.038)
base = PlyData.read("original.ply")["vertex"].data
patch = PlyData.read("east-patch.ply")["vertex"].data
PlyData([PlyElement.describe(np.concatenate([base, patch]), "vertex")]).write(
    "side-candidate.ply"
)
