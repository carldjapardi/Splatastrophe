from anchors import bases, sz
import numpy as np, json
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

rows = json.load(open("captures.json"))
ids = [0, 1, 2, 4, 5]
f = 640 / np.tan(np.deg2rad(43.5))
geo = np.array(
    [[(m["lng"] + 0.00957) * 69300, (m["lat"] - 51.48284) * 111200, 2] for m in rows]
)
a = np.arctan2(-geo[:, 0], -geo[:, 1])
ph = np.deg2rad(17)
d = np.stack(
    [np.sin(a) * np.cos(ph), np.cos(a) * np.cos(ph), np.ones(6) * np.sin(ph)], 1
)
right = np.stack([np.cos(a), -np.sin(a), np.zeros(6)], 1)
Rinit = np.stack([right, np.cross(d, right), d], 1)
marks = {
    "base0": {j: vs[0] for j, vs in bases.items()},
    "base1": {j: vs[1] for j, vs in bases.items()},
    "base2": {j: vs[2] for j, vs in bases.items()},
    "top0": {0: [211, 105], 1: [212, 34], 2: [128, 41]},
    "top1": {0: [248, 46], 5: [304, 60]},
    "top2": {0: [304, 27], 2: [347, 32], 4: [322, 42], 5: [360, 136]},
    "tip2": {0: [434, 188], 2: [505, 201], 4: [408, 195], 5: [400, 289]},
    "tip0": {0: [194, 252], 1: [161, 211]},
}
marks.pop("tip0")
names = list(marks)
initial = []
for name, l in marks.items():
    A = []
    for j, uv in l.items():
        xy = (np.array(uv) * sz - [640, 450]) / f
        P = np.c_[Rinit[j], -Rinit[j] @ geo[j]]
        A.extend([xy[0] * P[2] - P[0], xy[1] * P[2] - P[1]])
    _, _, v = np.linalg.svd(A)
    initial.append(v[-1, :3] / v[-1, 3])


def unpack(x):
    dz = x[:30].reshape(5, 6)
    R = Rinit.copy()
    C = geo.copy()
    for t, j in enumerate(ids):
        R[j] = Rotation.from_rotvec(dz[t, :3]).as_matrix() @ Rinit[j]
        C[j] += dz[t, 3:]
    return R, C, x[30:].reshape(-1, 3), dz


def project(p, R, C):
    q = (p - C) @ R.T
    return q[..., :2] / q[..., 2:] * f + [640, 450]


def fun(x):
    R, C, p, dz = unpack(x)
    vals = []
    for k, ls in enumerate(marks.values()):
        for j, uv in ls.items():
            vals.extend((project(p[k], R[j], C[j]) / sz - uv) / 1.7)
    vals.extend((dz[:, :3] / 0.10).flatten())
    vals.extend((dz[:, 3:] / 1.8).flatten())
    # The wooden mast axes have small measured rake. Match freely triangulated mast tops and feet.
    for i in range(3):
        vals.extend((p[3 + i, :2] - p[i, :2]) / 2.0)
    return vals


res = least_squares(
    fun, np.r_[np.zeros(30), np.array(initial).flatten()], loss="soft_l1", max_nfev=400
)
R, C, P, D = unpack(res.x)
if __name__ == "__main__":
    print("anchors", list(zip(names, P.round(1))))
    for k, ls in enumerate(marks.values()):
        print(
            names[k],
            {
                j: np.round(project(P[k], R[j], C[j]) / sz - uv, 1).tolist()
                for j, uv in ls.items()
            },
        )
    np.savez("geometry.npz", R=R, C=C, P=P)
