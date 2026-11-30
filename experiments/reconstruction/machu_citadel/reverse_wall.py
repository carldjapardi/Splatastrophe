"""Register the two visible outer north-facing storehouse walls from Huayna Picchu.
Each homography is restricted to the extant plane from the ministry site mesh.
The illustrated huts have several schematic roofs. No roof/terrain is transferred.
"""

from pathlib import Path
import numpy as np, cv2, json, hashlib
from PIL import Image, ImageDraw
from scipy.ndimage import minimum_filter
import os

D = Path(os.environ.get("MACHU_WORKSPACE", "/tmp/trevi-stitch/machu"))
S = D / "scene.npz"
a = np.load(S)
p = a["p"][:2080000]
n = a["n"][:2080000]
F = np.array([0.613433, 0.789747, 0])
T = np.array([-0.789747, 0.613433, 0])
raw = np.asarray(Image.open(D / "reverse.jpg").crop((1080, 2020, 1740, 2440)))
eye = np.array([-33, 902, 293])
view = eye - p
norm = np.linalg.norm(view, axis=1)


def basis(az, pi):
    az, pi = np.deg2rad([az, pi])
    return np.array(
        [
            [np.cos(az), -np.sin(az), 0],
            [-np.sin(az) * np.sin(pi), -np.cos(az) * np.sin(pi), np.cos(pi)],
            [np.sin(az) * np.cos(pi), np.cos(az) * np.cos(pi), np.sin(pi)],
        ]
    )


xyz = (p - eye) @ basis(176.65, -15.4).T
uv = np.rint(
    (xyz[:, :2] / xyz[:, 2:]) * [30600, -30600] + [(500 - 274) * 18, (351 - 275) * 18]
).astype("i")
gx = np.clip(uv[:, 0], 0, 759)
gy = np.clip(uv[:, 1], 0, 709)
ok = (uv[:, 0] == gx) & (uv[:, 1] == gy)
depth = np.full((710, 760), np.inf, "f")
np.minimum.at(depth, (gy[ok], gx[ok]), xyz[ok, 2])
depth = minimum_filter(depth, 7)
seen = ok & (xyz[:, 2] < depth[gy, gx] + 0.65)
pc = p @ F
tc = p @ T
# Pixel corners are the sunlit stone facade below the eaves. For both, the
# left and right eave junctions and their corresponding stone/plinth corners
# order from top-left clockwise. Leave a border for thatch and adjacent trees.
walls = [
    (-24.2, [[175, 313], [274, 337], [274, 373], [175, 342]]),
    (-40.7, [[508, 80], [564, 90], [564, 113], [508, 101]]),
]
IDs = []
RGB = []
W = []
record = []
draw = ImageDraw.Draw(im := Image.fromarray(raw))
for plane, corners in walls:
    mask = (
        (np.arange(len(p)) < 940000)
        & ok
        & (abs(pc - plane) < 0.06)
        & (abs(n @ F) > 0.999)
    )
    ids = np.flatnonzero(mask)
    axis = tc[ids]
    h = p[ids, 2]
    lo, hi = np.percentile(axis, [0.1, 99.9])
    bot, top = np.percentile(h, [0.1, 99.9])
    # T points toward the photo's right. Choose by actual perspective ordering.
    if np.corrcoef(axis, uv[ids, 0])[0, 1] < 0:
        lo, hi = hi, lo
    u = (axis - lo) / (hi - lo)
    v = (top - h) / (top - bot)
    unit = np.column_stack([u, v]).astype("f")
    H = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(corners)
    )
    coords = cv2.perspectiveTransform(unit[:, None, :], H)[:, 0]
    i, j = np.rint(coords).astype(int).T
    keep = (unit.min(1) > 0.06) & (unit.max(1) < 0.94) & seen[ids]
    q = ids[keep]
    RGB.append(raw[j[keep], i[keep]])
    IDs.append(q)
    W.append(np.full(len(q), 0.70, "f"))
    draw.line(corners + [corners[0]], fill="cyan", width=2)
    record.append(
        dict(
            plane=plane,
            stored_sites=len(q),
            world_limits=[lo, hi, bot, top],
            corners=corners,
            world_centre=p[q].mean(0).tolist(),
        )
    )
im.save(D / "wall-controls.jpg")
ids = np.concatenate(IDs)
rgb = np.concatenate(RGB)
w = np.concatenate(W)
np.savez_compressed(D / "reverse-wall.npz", ids=ids, rgb=rgb, weight=w)
(D / "wall-qa.json").write_text(json.dumps(record, indent=2))
print(record)
