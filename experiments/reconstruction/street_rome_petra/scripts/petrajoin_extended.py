from raster import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from pathlib import Path
import json

v, c = read("petra-all.ply")
sidx = np.load("pet-index1.npy")
cams = {
    int(k[0]): {key: np.array(val) for key, val in d.items()}
    for k, d in json.load(open("petra-cameras.json")).items()
}
dense = np.load("petra-dense-custom.npz")
d = dense["xyz"]
m = cams[4]
q = (d @ m["R"].T + m["t"]) @ m["K"].T
uv = q[:, :2] / q[:, 2:]
tree = cKDTree(uv)
# Architectural correspondences between credited source and registered front photograph.
ties = np.array(
    [
        [164, 212, 93, 173],
        [213, 205, 183, 161],
        [245, 205, 232, 153],
        [278, 208, 320, 148],
        [177, 230, 106, 199],
        [209, 237, 177, 211],
        [235, 237, 239, 203],
        [264, 236, 302, 189],
        [185, 295, 127, 326],
        [208, 305, 178, 332],
        [236, 304, 244, 329],
        [259, 299, 296, 322],
        [224, 140, 201, 81],
        [211, 155, 178, 102],
        [244, 156, 229, 97],
        [179, 154, 131, 114],
        [195, 156, 162, 106],
        [255, 147, 248, 90],
        [280, 146, 298, 76],
        [174, 193, 114, 164],
        [267, 194, 285, 145],
        [163, 123, 109, 68],
        [291, 110, 301, 24],
    ],
    float,
)
raw = np.rint(ties[:, :2] / 0.6).astype(int)
world = []
for x, y in raw:
    ii = sidx[y, x]
    if ii < 0:
        loc = sidx[y - 7 : y + 8, x - 7 : x + 8]
        yy, xx = np.where(loc >= 0)
        k = np.argmin((yy - 7) ** 2 + (xx - 7) ** 2)
        ii = loc[yy[k], xx[k]]
    world.append(v[ii])
world = np.array(world)
obs = ties[:, 2:] * 1400 / 420
dist, ii = tree.query(obs, k=40)
target = np.median(d[ii], axis=1)


def sim(p, v):
    return Rotation.from_rotvec(v[:3]).apply(p) * np.exp(v[3]) + v[4:]


A = world - world.mean(0)
B = target - target.mean(0)
rot, _ = Rotation.align_vectors(B / np.linalg.norm(B), A / np.linalg.norm(A))
scale = np.linalg.norm(B) / np.linalg.norm(A)
x = np.r_[
    rot.as_rotvec(), np.log(scale), target.mean(0) - rot.apply(world.mean(0)) * scale
]
fit = least_squares(
    lambda x: (sim(world, x) - target).ravel(), x, loss="soft_l1", f_scale=scale * 0.007
).x
print(
    "similarity relative errors",
    np.round(np.linalg.norm(sim(world, fit) - target, axis=1) / np.exp(fit[3]), 3),
)
# Refine against the true dense surface with robust point-to-point ICP trimmed to inliers.
select = np.random.default_rng(15).choice(len(d), min(70000, len(d)), replace=False)
ds = d[select]
sub = np.arange(0, len(v), 3)
step = fit.copy()
for k in range(5):
    wt = sim(v[sub], step)
    dis, match = cKDTree(wt).query(ds, workers=3)
    keep = dis < np.percentile(dis, 65)
    # Bound updates around the manually registered landmark solution with 23 retained anchors.
    src = np.r_[v[sub[match[keep]]][::18], np.repeat(world, 7, axis=0)]
    tg = np.r_[ds[keep][::18], np.repeat(target, 7, axis=0)]
    step = least_squares(
        lambda x: (sim(src, x) - tg).ravel(),
        step,
        loss="soft_l1",
        f_scale=scale * 0.005,
        max_nfev=45,
    ).x
wt = sim(v, step)
print(
    "refined relative med landmark error",
    np.median(np.linalg.norm(sim(world, step) - target, axis=1)) / np.exp(step[3]),
)
ori = np.load("petra-orientation.npz")
unit = (wt - ori["center"]) @ ori["basis"] / ori["scale"] - ori["offset"]
# Only retain the stone patch observed by the independently surveyed photographs.
colors = c.astype("f") / 255
sum_rgb = np.zeros_like(colors)
weights = np.zeros(len(v), "f")
best = np.zeros(len(v), "f")
coverage = np.zeros(len(v), "u1")
for j, m in cams.items():
    q = wt @ m["R"].T + m["t"]
    z = q[:, 2]
    x = q @ m["K"].T
    uv = x[:, :2] / x[:, 2:]
    pix = np.rint(uv).astype("i")
    inside = (
        (z > 0)
        & (pix[:, 0] >= 0)
        & (pix[:, 0] < 1400)
        & (pix[:, 1] >= 0)
        & (pix[:, 1] < 1280)
    )
    mask = np.zeros((1280, 1400), "uint8")

    authored = {
        0: [
            (71, 252),
            (91, 177),
            (123, 51),
            (134, 22),
            (312, 17),
            (330, 64),
            (328, 163),
            (352, 282),
            (269, 281),
            (237, 273),
            (177, 264),
            (147, 265),
        ],
        1: [
            (76, 322),
            (127, 115),
            (272, 52),
            (287, 64),
            (321, 321),
            (239, 324),
            (185, 323),
            (124, 324),
        ],
        2: [(96, 326), (137, 132), (270, 63), (289, 310), (272, 324), (147, 327)],
        4: [
            (25, 340),
            (75, 172),
            (110, 68),
            (294, 21),
            (337, 96),
            (384, 322),
            (340, 326),
            (292, 327),
            (186, 340),
            (85, 346),
        ],
    }
    cv2.fillPoly(mask, [np.rint(np.array(authored[j]) * 1400 / 420).astype(int)], 255)
    ids = np.flatnonzero(inside)
    inside[ids] &= mask[pix[ids, 1], pix[ids, 0]] > 0
    ids = np.flatnonzero(inside)
    coverage[ids] += 1
    from scipy.ndimage import minimum_filter

    depth = np.full((1280, 1400), np.inf, "f")
    np.minimum.at(depth, (pix[ids, 1], pix[ids, 0]), z[ids])
    depth = minimum_filter(depth, size=7)
    ids = ids[z[ids] - depth[pix[ids, 1], pix[ids, 0]] < scale * 0.020]
    im = cv2.imread(f"petra-photos/{j}.jpg")[:, :, ::-1]
    col = im[pix[ids, 1], pix[ids, 0]] / 255
    # Choose one registered perspective for detail, reserving the other three for visibility tests.
    w = {0: 0.74, 1: 0.72, 2: 0.63, 4: 0.92}[j]
    good = w > best[ids]
    new = ids[good]
    sum_rgb[new] = col[good]
    best[new] = w
# Keep scan only where the Google stereo cloud lacks a measured surface, so its 3-D relief wins.
denseply = PlyData.read("petra.ply")["vertex"].data
dv = np.stack([denseply[k] for k in "xyz"], 1)
dist = cKDTree(dv).query(unit, k=1, workers=3)[0]
keep = (
    (coverage >= 2)
    & (best > 0.1)
    & (unit[:, 2] > -0.008)
    & (unit[:, 2] < 1.025)
    & (dist > 0.005)
    & (dist < 0.175)
)
# Carry original scan support into native coordinates without surface extrapolation.
base = PlyData.read("petra-all.ply")["vertex"].data[keep].copy()
nrot = Rotation.from_quat(np.stack([base[f"rot_{i}"] for i in [1, 2, 3, 0]], 1))
R = Rotation.from_matrix(ori["basis"].T) * Rotation.from_rotvec(step[:3])
quat = (R * nrot).as_quat()
for i, key in enumerate("xyz"):
    base[key] = unit[keep, i]
for i, j in enumerate([3, 0, 1, 2]):
    base[f"rot_{i}"] = quat[:, j]
for i in range(3):
    base[f"scale_{i}"] += np.log(np.exp(step[3]) / ori["scale"])
    base[f"f_dc_{i}"] = (
        sum_rgb[keep, i] * 0.86 + colors[keep, i] * 0.14 - 0.5
    ) / 0.28209479
from plyfile import PlyElement

PlyData([PlyElement.describe(np.concatenate([base, denseply]), "vertex")]).write(
    "petra-combined.ply"
)
Path("petra-registration.json").write_text(
    json.dumps(
        dict(
            transform=step.tolist(),
            scan_added=int(keep.sum()),
            retained_direct_stereo=int(len(dv)),
            manual_world=world.tolist(),
            manual_reference=target.tolist(),
            median_landmark_error_fraction_of_scan_extent=float(
                np.median(np.linalg.norm(sim(world, step) - target, axis=1))
                / np.exp(step[3])
            ),
        ),
        indent=2,
    )
)
