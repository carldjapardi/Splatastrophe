from pathlib import Path
import numpy as np, json, cv2
from scipy.spatial import cKDTree
from experiments.reconstruction.surface_landmarks.survey_landmarks import save

cams = {
    int(k[0]): {k: np.array(v) for k, v in d.items()}
    for k, d in json.load(open("petra-cameras.json")).items()
}
raw = np.load("petra-dense-custom.npz")
p = raw["xyz"]
c = raw["rgb"] / 255
pair = raw["pair"]
# Find an upright basis from straight architectural uprights in three photos, independent of GPS pitch.
straight = {
    0: [[(176, 179), (163, 259)], [(221, 180), (219, 264)], [(151, 174), (139, 248)]],
    1: [[(181, 229), (180, 322)], [(220, 226), (224, 320)]],
    4: [[(165, 212), (158, 332)], [(241, 210), (246, 329)]],
}
A = []
for j, lines in straight.items():
    R = cams[j]["R"]
    ki = np.linalg.inv(cams[j]["K"])
    for line in lines:
        rays = np.c_[np.array(line) * 1400 / 420, np.ones(2)] @ ki.T @ R
        norm = np.cross(*rays)
        A.append(norm / np.linalg.norm(norm))
up = np.linalg.svd(A)[2][-1]
up *= np.sign(up @ (-cams[0]["R"][1]))
center = np.median(p, axis=0)
eyes = np.array([-m["R"].T @ m["t"] for m in cams.values()])
toward = center - eyes.mean(0)
toward -= up * (toward @ up)
toward /= np.linalg.norm(toward)
right = np.cross(toward, up)
# Only the expanded sculpture face is expected; enforce the photomasked volume supported by the other cameras.
rgb8 = np.rint(c * 255).astype("uint8")
views = {i: cv2.imread(f"petra-photos/{i}.jpg")[:, :, ::-1] for i in cams}
support = np.zeros(len(p), "u1")
for j, m in cams.items():
    xyz = p @ m["R"].T + m["t"]
    q = xyz @ m["K"].T
    uv = np.rint(q[:, :2] / q[:, 2:]).astype(int)
    inside = (
        (xyz[:, 2] > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < 1400)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < 1280)
    )
    ii = np.flatnonzero(inside)
    v = views[j][uv[ii, 1], uv[ii, 0]].astype("int16")
    err = abs(v - rgb8[ii]).mean(1)
    support[ii] += err < 28
keep = support >= 3
p = p[keep]
c = c[keep]
pair = pair[keep]
basis = np.stack([right, toward, up], axis=1)
q = (p - center) @ basis
# Isolate a layer around the measured cliff façade to exclude triangulation outliers.
lo, hi = np.percentile(q, [0.35, 99.65], axis=0)
margin = (hi - lo) * [0.025, 0.08, 0.02]
keep = np.all((q > lo - margin) & (q < hi + margin), axis=1)
q = q[keep]
c = c[keep]
p = p[keep]
pair = pair[keep]
# Require close 3-D agreement with a different stereo pair before generating surfels.
extent = np.ptp(q[:, 2])
tol = extent * 0.012
ids = np.unique(pair, axis=0)
near = np.zeros(len(q), bool)
for ab in ids:
    own = (pair == ab).all(1)
    other = np.flatnonzero(~own)
    idx = np.flatnonzero(own)
    if len(other):
        near[idx] = cKDTree(q[other][::2]).query(q[idx], k=1, workers=3)[0] < tol
q = q[near]
c = c[near]
p = p[near]
# Smooth the two-sided stereo depth estimate locally; preserve the measured exterior trim and columns.
scale = np.ptp(q[:, 2])
unit = q / scale
voxel = 0.00085
key = np.floor((unit - unit.min(0)) / voxel).astype("i")
code = (
    key[:, 0].astype("int64") * 100000000
    + key[:, 1].astype("int64") * 10000
    + key[:, 2]
)
_, idx = np.unique(code, return_index=True)
unit = unit[idx]
c = c[idx]
p = p[idx]
tree = cKDTree(unit)
nn = tree.query(unit, k=12, workers=3)[1]
delta = unit[nn] - unit[nn].mean(1)[:, None, :]
normal = np.linalg.eigh(np.einsum("nki,nkj->nij", delta, delta))[1][:, :, 0]
normal *= np.where(normal[:, 1:2] > 0, -1, 1)
sigma = np.clip(np.linalg.norm(unit[nn[:, 5]] - unit, axis=1) * 1.00, 0.0014, 0.0060)
offset = (unit.min(0) + unit.max(0)) / 2
offset[2] = unit[:, 2].min()
unit -= offset
save(Path("petra.ply"), unit, normal, c, sigma, 0.34)
np.savez_compressed(
    "petra-orientation.npz", center=center, basis=basis, scale=scale, offset=offset
)
Path("petra-stats.json").write_text(
    json.dumps(
        dict(
            raw_pairs=len(raw["xyz"]),
            support_three=int((support >= 3).sum()),
            mutual=int(near.sum()),
            exported=len(unit),
            bounds=[unit.min(0).tolist(), unit.max(0).tolist()],
            fitted_cameras=4,
            sparse_tracks=658,
            heldout_camera=3,
        ),
        indent=2,
    )
)
