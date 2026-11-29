"""Sample the registered AGEA orthophoto inside the Palazzo Poli roof footprint."""

import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from ..survey_landmarks import save

img = cv2.imread("roofs.jpg")
polygon = np.array(
    json.load(open("palazzo-poli.geojson"))["geometry"]["coordinates"][0]
)


def pixels(deg):
    return (deg - [12.48265, 41.90152]) * [768 / 0.00103, -680 / 0.00068]


p2 = pixels(polygon)
mask = np.zeros(img.shape[:2], np.uint8)
cv2.fillPoly(mask, [np.rint(p2).astype(int)], 255)
# Cut 0.55m in from cadastral boundaries, accounting for roof and street orthophoto displacement.
mask = cv2.erode(mask, np.ones((11, 11), np.uint8))
yy, xx = np.nonzero(mask[::2, ::2])
xx *= 2
yy *= 2
degrees = np.c_[xx, yy] / [768 / 0.00103, -680 / 0.00068] + [12.48265, 41.90152]
corner = np.array([12.483532, 41.901138])
west = np.array([12.482966, 41.900988])
metric = np.array([82946, 111079])
horizontal = (west - corner) * metric
length = np.linalg.norm(horizontal)
horizontal /= length
inward = np.array([horizontal[1], -horizontal[0]])
meter = (degrees - corner) * metric
native_per_m = 31.25 / length
x = 7.05 + native_per_m * (meter @ inward)
y = -15.82 + native_per_m * (meter @ horizontal)
# One 2003 WFS unit covers the main palace roof; use the native front eave level.
z = np.full_like(x, 19.60)
pos = np.c_[x, y, z]
normal = np.tile([0.0, 0.0, 1.0], (len(x), 1))
save(Path("roof-patch.ply"), pos, normal, img[yy, xx, ::-1] / 255, 0.105)
base = PlyData.read("side-candidate.ply")["vertex"].data
new = PlyData.read("roof-patch.ply")["vertex"].data
PlyData([PlyElement.describe(np.concatenate([base, new]), "vertex")]).write(
    "palazzo.ply"
)
print("front metric length", length, "native per m", native_per_m)
