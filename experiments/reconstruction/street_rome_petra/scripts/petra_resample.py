from raster import *
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
from pathlib import Path
from experiments.reconstruction.surface_landmarks.survey_landmarks import save
import json

cs = {
    int(k[0]): {k: np.array(v) for k, v in d.items()}
    for k, d in json.load(open("petra-cameras.json")).items()
}
o = np.load("petra-orientation.npz")
sv, sc = read("petra-all.ply")
pars = np.array(json.load(open("petra-registration.json"))["transform"])
sv = Rotation.from_rotvec(pars[:3]).apply(sv) * np.exp(pars[3]) + pars[4:]
base = PlyData.read("petra-combined.ply")["vertex"].data
vv = np.stack([base[k] for k in "xyz"], 1)
world = (vv + o["offset"]) * o["scale"] @ o["basis"].T + o["center"]


def depths(points, m):
    q = points @ m["R"].T + m["t"]
    uv = q @ m["K"].T
    ij = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
    valid = (
        (q[:, 2] > 0)
        & (ij[:, 0] >= 0)
        & (ij[:, 0] < 1400)
        & (ij[:, 1] >= 0)
        & (ij[:, 1] < 1280)
    )
    it = np.flatnonzero(valid)
    z = np.full((1280, 1400), np.inf, "f")
    np.minimum.at(z, (ij[it, 1], ij[it, 0]), q[it, 2])
    d, n = distance_transform_edt(~np.isfinite(z), return_indices=True)
    return z[n[0], n[1]], d, ij, q[:, 2]


polys = {
    4: [
        (30, 339),
        (69, 194),
        (101, 88),
        (109, 68),
        (293, 22),
        (314, 46),
        (327, 121),
        (355, 226),
        (374, 318),
        (361, 324),
        (266, 330),
        (198, 336),
        (109, 341),
    ],
    0: [
        (76, 251),
        (91, 175),
        (119, 73),
        (135, 24),
        (309, 18),
        (318, 60),
        (325, 137),
        (348, 271),
        (270, 274),
        (200, 264),
        (127, 261),
    ],
}
ak = None
layers = {}
for j in [4, 0]:
    m = cs[j]
    d0, g0, ij, origz = depths(world, m)
    ds, gs, *_ = depths(sv, m)
    src = cv2.imread(f"petra-photos/{j}.jpg")[:, :, ::-1]
    mask = np.zeros((1280, 1400), "u1")
    cv2.fillPoly(mask, [np.rint(np.array(polys[j]) * 1400 / 420).astype("i")], 255)
    mask = cv2.erode(mask, np.ones((6, 6), "u1")) > 0
    # Every pixel's depth originates in stereo/registered scan geometry. The only gaps
    # bridged are at most twelve source pixels inside an observed architectural photograph.
    ok = mask & ((g0 < 12) | (gs < 8))
    z = np.where(g0 < 8, d0, ds)
    z = cv2.medianBlur(z.astype("f"), 5)
    z = cv2.bilateralFilter(z, 9, 0.20, 4)
    Y, X = np.indices(z.shape)
    step = 2 if j == 4 else 3
    retain = ok & (Y % step == 0) & (X % step == 0)
    y, x = np.nonzero(retain)
    bp = np.stack((x, y, np.ones(len(x))), axis=1) @ np.linalg.inv(m["K"]).T
    wp = (bp * z[y, x, None] - m["t"]) @ m["R"]
    u = (wp - o["center"]) @ o["basis"] / o["scale"] - o["offset"]
    # Remove far-side canyon hits and geometry outside the verified facade envelope.
    from scipy.spatial import cKDTree

    within = (
        (u[:, 0] > -0.34)
        & (u[:, 0] < 0.35)
        & (u[:, 1] > -0.255)
        & (u[:, 1] < 0.255)
        & (u[:, 2] > -0.009)
        & (u[:, 2] < 1.017)
    )
    supplied = cKDTree(vv[::4]).query(u, workers=3)[0] < 0.047
    within &= supplied
    u = u[within]
    wp = wp[within]
    y = y[within]
    x = x[within]
    if j == 0 and ak is not None:
        # Extend the side only where its actual observed surface is invisible from primary.
        m1 = cs[4]
        q = wp @ m1["R"].T + m1["t"]
        up = q @ m1["K"].T
        p2 = np.rint(up[:, :2] / up[:, 2:]).astype(int)
        it = (p2[:, 0] >= 0) & (p2[:, 0] < 1400) & (p2[:, 1] >= 0) & (p2[:, 1] < 1280)
        seen = np.zeros(len(wp), bool)
        ii = np.flatnonzero(it)
        seen[ii] = ak[p2[ii, 1], p2[ii, 0]] & (
            abs(q[ii, 2] - az[p2[ii, 1], p2[ii, 0]]) < o["scale"] * 0.032
        )
        u = u[~seen]
        wp = wp[~seen]
        y = y[~seen]
        x = x[~seen]
    # Normal follows the observed 3D relief, with a camera-facing fallback on depth discontinuities.
    dX = np.gradient(z, axis=1)[y, x]
    dY = np.gradient(z, axis=0)[y, x]
    pb = np.stack([x, y, np.ones(len(x))], axis=1) @ np.linalg.inv(m["K"]).T
    tx = pb * dX[:, None] + [1, 0, 0] * np.broadcast_to(
        z[y, x, None] / m["K"][0, 0], (len(x), 3)
    )
    ty = pb * dY[:, None] + [0, 1, 0] * np.broadcast_to(
        z[y, x, None] / m["K"][1, 1], (len(x), 3)
    )
    n = -np.cross(tx, ty)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    n = n @ m["R"] @ o["basis"]
    sig = z[y, x] / m["K"][0, 0] / o["scale"] * step * 0.90
    save(
        Path(f"pet-layer{j}.ply"),
        u,
        n,
        src[y, x] / 255,
        np.clip(sig, 0.0007, 0.0048),
        0.30,
    )
    layers[j] = PlyData.read(f"pet-layer{j}.ply")["vertex"].data
    if j == 4:
        ak = ok
        az = z
        outvalid = (
            (ij[:, 0] >= 0) & (ij[:, 0] < 1400) & (ij[:, 1] >= 0) & (ij[:, 1] < 1280)
        )
        ii = np.flatnonzero(outvalid)
        replace = np.zeros(len(base), bool)
        replace[ii] = ok[ij[ii, 1], ij[ii, 0]] & (
            abs(origz[ii] - z[ij[ii, 1], ij[ii, 0]]) < o["scale"] * 0.065
        )
PlyData(
    [
        PlyElement.describe(
            np.concatenate([base[~replace], layers[4], layers[0]]), "vertex"
        )
    ]
).write("petra-photographic.ply")
print("base retained", int((~replace).sum()))
