import argparse, json
import trimesh
from pathlib import Path
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from experiments.reconstruction.surface_landmarks.survey_landmarks import save
from projection import project

parser = argparse.ArgumentParser(
    description="Align the Liberty Island video scan to 3DEP returns and project photographs onto visible points."
)
parser.add_argument("directory", type=Path)
R = parser.parse_args().directory
scene = trimesh.load_scene(R / "scan.glb", process=False)
raw_points = []
raw_colors = []
for node in scene.graph.nodes_geometry:
    matrix, name = scene.graph[node]
    cloud = scene.geometry[name]
    raw_points.append(trimesh.transform_points(cloud.vertices, matrix))
    raw_colors.append(cloud.colors[:, :3])
m = np.vstack(raw_points)
c = np.vstack(raw_colors)
q = np.c_[m[:, 0], -m[:, 2], m[:, 1] - m[:, 1].min()]
laser = np.load(R / "laser.npy")[:, :3]
laser = laser[
    (laser[:, 2] > 18) & (np.linalg.norm(laser[:, :2] - [-5, 0], axis=1) < 21)
]
rng = np.random.default_rng(104)
idx = np.unique(np.round(laser / 0.8).astype(int), axis=0, return_index=True)[1]
laser = laser[idx]
ix = np.unique(np.round(q / 0.032).astype(int), axis=0, return_index=True)[1]
t = cKDTree(q[ix])


def mat(a):
    a = np.deg2rad(a)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def loss(v):
    a, dx, dy, dz, scale = v
    p = ((laser - [dx, dy, dz]) @ mat(a)) / scale
    d, _ = t.query(p, k=1)
    return np.minimum(4, d * scale).mean()


fits = []
for a in np.arange(0, 360, 30):
    sc = 14.7
    center = q[q[:, 2] > 3].mean(0) * sc @ mat(a).T
    v = [a, -5 - center[0], -center[1], 0.5, sc]
    fit = minimize(
        loss,
        v,
        method="Powell",
        bounds=[
            (a - 23, a + 23),
            (v[1] - 15, v[1] + 15),
            (v[2] - 15, v[2] + 15),
            (-4, 8),
            (13.5, 16),
        ],
        options={"maxiter": 5, "xtol": 0.03},
    )
    fits.append((fit.fun, fit.x.tolist()))
err, par = min(fits)
a, dx, dy, dz, sc = par
print("survey fit", err, par, flush=True)
p = q @ mat(a).T * sc + [dx, dy, dz]
tree = cKDTree(p)
norm = np.empty_like(p)
sigma = np.empty(len(p))
for i in range(0, len(p), 30000):
    sl = slice(i, i + 30000)
    ds, nn = tree.query(p[sl], k=9)
    patch = p[nn]
    patch -= patch.mean(1, keepdims=True)
    _, b = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)
    norm[sl] = b[:, :, 0]
    sigma[sl] = np.clip(ds[:, -1] * 0.54, 0.09, 0.62)
# Recolour artist-supplied copper finish using actual Street View coverage at Liberty Island.
trans = {
    "00": ([370.66, 253.82], [383, 253], [362.82, 375.58], [380, 375]),
    "01": ([394.91, 253.86], [393, 263], [374.24, 366.49], [370, 364]),
    "06": ([364.08, 283.87], [369, 291], [381.92, 387.88], [386, 387]),
    "07": ([360.08, 273.83], [357, 286], [372.82, 385.98], [375, 386]),
}


def transform(uv, controls):
    a, b, c, d = np.array(controls)
    u = c - a
    t = d - b
    scale = (t @ u) / (u @ u)
    rot = (t[1] * u[0] - t[0] * u[1]) / (u @ u)
    return (uv - a) @ np.array([[scale, rot], [-rot, scale]]) + b


polygons = {
    "00": (
        [285, 233],
        [
            (98, 20),
            (103, 28),
            (98, 56),
            (114, 61),
            (108, 72),
            (121, 92),
            (124, 123),
            (117, 134),
            (140, 156),
            (137, 195),
            (150, 222),
            (141, 238),
            (42, 221),
            (50, 177),
            (48, 164),
            (78, 140),
            (85, 104),
            (83, 83),
            (90, 54),
        ],
    ),
    "01": (
        [309, 233],
        [
            (84, 28),
            (91, 28),
            (90, 39),
            (80, 58),
            (81, 70),
            (87, 84),
            (85, 118),
            (88, 128),
            (98, 134),
            (98, 138),
            (104, 143),
            (100, 164),
            (101, 196),
            (109, 210),
            (113, 236),
            (5, 237),
            (11, 213),
            (16, 199),
            (18, 157),
            (15, 144),
            (27, 141),
            (30, 135),
            (42, 133),
            (51, 113),
            (53, 83),
            (61, 62),
            (73, 56),
        ],
    ),
    "06": (
        [279, 263],
        [
            (90, 16),
            (96, 18),
            (96, 31),
            (105, 48),
            (112, 43),
            (120, 50),
            (121, 60),
            (132, 68),
            (133, 81),
            (124, 89),
            (126, 112),
            (138, 122),
            (155, 131),
            (151, 152),
            (151, 185),
            (158, 195),
            (162, 216),
            (165, 226),
            (53, 220),
            (62, 197),
            (67, 191),
            (69, 148),
            (66, 138),
            (91, 121),
            (95, 115),
            (94, 80),
            (94, 63),
            (97, 55),
            (90, 36),
            (87, 30),
        ],
    ),
}
for cam, (off, poly) in polygons.items():
    im = cv2.imread(str(R / f"v{cam}.jpg"))
    seed = np.zeros(im.shape[:2], "uint8")
    cv2.fillPoly(seed, [np.array(poly, np.int32) + np.array(off, np.int32)], 1)
    outer = cv2.dilate(seed, np.ones((19, 19), "uint8"))
    inner = cv2.erode(seed, np.ones((11, 11), "uint8"))
    mask = np.where(
        outer == 0,
        cv2.GC_BGD,
        np.where(inner, cv2.GC_FGD, np.where(seed, cv2.GC_PR_FGD, cv2.GC_PR_BGD)),
    ).astype("uint8")
    cv2.grabCut(im, mask, None, None, None, 6, cv2.GC_INIT_WITH_MASK)
    fg = (mask % 2).astype("uint8")
    cv2.imwrite(str(R / f"mask{cam}.png"), fg * 255)
den = np.zeros(len(p))
color = np.zeros_like(p)
body = p[:, 2] > 48
for cam, anc in trans.items():
    js = json.load(open(R / f"v{cam}.json"))
    im = cv2.imread(str(R / f"v{cam}.jpg"))[:, :, ::-1]
    uv, z = project(p, js, (40.68925, -74.04450))
    u = transform(uv, anc)
    ij = np.clip(np.rint(u).astype(int), 0, 767)
    dep = np.full((768, 768), 1e5)
    np.minimum.at(dep, (ij[:, 1], ij[:, 0]), z)
    rgb = im[ij[:, 1], ij[:, 0]].astype(float)
    vis = (
        (z > 1)
        & (z < dep[ij[:, 1], ij[:, 0]] + 1.0)
        & (p[:, 2] > 20)
        & (u.min(1) >= 0)
        & (u.max(1) < 768)
        & (rgb[:, 2] < rgb[:, 1] * 1.06 + 1)
    )
    if cam == "07":
        held = rgb, vis
        continue
    mask = cv2.imread(str(R / f"mask{cam}.png"), 0)
    vis &= mask[ij[:, 1], ij[:, 0]] > 0
    den += vis
    color[vis] += rgb[vis]
known = den > 0
color[known] /= den[known, None]
for sel in [body, ~body]:
    valid = sel & known
    unknown = sel & ~known
    neighbor = cKDTree(p[valid])
    dst, ix = neighbor.query(p[unknown], k=4)
    w = 1 / (1 + dst) ** 2
    near = (color[valid][ix] * w[:, :, None]).sum(1) / w.sum(1)[:, None]
    luma = c.mean(1)
    ref = np.median(luma[valid])
    prior = np.median(color[valid], axis=0) * np.clip(
        (luma[unknown, None] + 12) / (ref + 12), 0.42, 1.65
    )
    mix = np.exp(-dst[:, :1] / 2.8) * 0.6
    color[unknown] = near * mix + (1 - mix) * prior
# Preserve the archive's original park vegetation and fort walls below the Google footprint.
ground = p[:, 2] < 18
color[ground] = np.clip(c[ground].astype(float) * 1.2, 0, 255)
heldrgb, vis = held
seen = known & vis
stats = dict(
    registration_capped_mean_m=err,
    pose=par,
    laser_voxels=len(laser),
    total=len(p),
    photo_colored=int(known.sum()),
    heldout_samples=int(seen.sum()),
    heldout_mae=float(abs(color[seen] - heldrgb[seen]).mean()),
)
print(stats, flush=True)
(R / "liberty-result.json").write_text(json.dumps(stats, indent=2))
save(R / "model.ply", p * 0.05, norm, color / 255, sigma * 0.05, thin=0.65)
