"""Sample Rome’s building-volume elevations on either side of the palace boundary."""

import json

import numpy as np
from matplotlib.path import Path

poly = np.array(json.load(open("palazzo-poli.geojson"))["geometry"]["coordinates"][0])
metric = np.array([82946, 111079])
origin = poly[0]


def m(p):
    return (np.array(p)[..., :2] - origin) * metric


p = m(poly)
blocks = []
for f in json.load(open("volume0.json"))["features"]:
    for pol in f["geometry"]["coordinates"]:
        rings = [Path(m(r)) for r in pol]
        blocks.append((f["properties"]["classid"], f["properties"]["un_vol_qe"], rings))


def flags(points):
    z = np.zeros(len(points))
    for k, h, rings in blocks:
        contained = rings[0].contains_points(points)
        for ring in rings[1:]:
            contained &= ~ring.contains_points(points)
        z = np.where(contained, np.maximum(z, h), z)
    return z


for i, (a, b) in enumerate(zip(p[:-1], p[1:])):
    v = b - a
    l = np.linalg.norm(v)
    n = np.array([-v[1], v[0]]) / l
    t = np.linspace(0.15, 0.85, 5)
    c = a + t[:, None] * v
    print(
        i,
        "length",
        round(l, 1),
        "left",
        np.round(flags(c + n * 2), 1),
        "right",
        np.round(flags(c - n * 2), 1),
    )
