"""Add only measured exposed wall extents and mark unphotographed surfaces with neutral color."""

from pathlib import Path as FsPath

import numpy as np
from plyfile import PlyData, PlyElement

from ..survey_landmarks import save
from .boundaries import flags, metric, origin, p

corner = np.array([12.483532, 41.901138])
west = np.array([12.482966, 41.900988])
axis = (west - corner) * metric
s = 31.25 / np.linalg.norm(axis)
axis /= np.linalg.norm(axis)
inside = np.array([axis[1], -axis[0]])
survey_eave = 41.14
survey_floor = 19.70
pos = []
norm = []
cols = []
types = []
grain = 0.16
for i, (a, b) in enumerate(zip(p[:-1], p[1:])):
    if i >= 19:
        continue
    v = b - a
    length = np.linalg.norm(v)
    out = np.array([-v[1], v[0]]) / length
    stations = (
        (np.arange(int(np.ceil(length / grain))) + 0.5)
        * length
        / np.ceil(length / grain)
    )
    c = a + stations[:, None] * v / length
    adjacent = flags(c + 2 * out)
    own = flags(c - 2 * out)
    for a2, h, hh in zip(c, adjacent, own):
        if abs(hh - survey_eave) > 0.05:
            continue
        # Exposed exterior surfaces are supported by the mapped exterior-versus-interior
        # height difference. Abutting land parcels are intentionally left open.
        lo = max(survey_floor, h)
        if lo >= survey_eave:
            continue
        zs = np.arange(lo + grain / 2, survey_eave, grain)
        if not len(zs):
            continue
        offset = 0.48 if i in [0, 1, 2, 18] else 0.22
        meter = a2 + (origin - corner) * metric - out * offset
        world = np.stack(
            [
                np.full(len(zs), 7.05 + s * (meter @ inside)),
                np.full(len(zs), -15.82 + s * (meter @ axis)),
                19.60 + (zs - survey_eave) * s,
            ],
            axis=1,
        )
        direction = np.array([out @ inside, out @ axis, 0.0])
        # Uniform diagrammatic stone tint makes unphotographed walls distinguishable.
        scalar = 0.84 + 0.12 * max(0, direction @ np.array([-0.4, -0.6, 0.0]))
        rgb = np.array([0.68, 0.65, 0.59]) * scalar
        pos.extend(world)
        norm.extend(np.tile(direction, (len(zs), 1)))
        cols.extend(np.tile(rgb, (len(zs), 1)))
        types.extend([i] * len(zs))
save(
    FsPath("wall-envelope.ply"),
    np.array(pos),
    np.array(norm),
    np.array(cols),
    s * grain * 0.86,
)
original = PlyData.read("palazzo-west.ply")["vertex"].data
patch = PlyData.read("wall-envelope.ply")["vertex"].data
PlyData([PlyElement.describe(np.concatenate((original, patch)), "vertex")]).write(
    "envelope.ply"
)
print("per-wall", np.unique(types, return_counts=True))
