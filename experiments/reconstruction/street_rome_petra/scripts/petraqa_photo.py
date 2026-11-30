from raster import *
from pathlib import Path
import json

cs = {
    int(k[0]): {k: np.array(v) for k, v in d.items()}
    for k, d in json.load(open("petra-cameras.json")).items()
}
ori = np.load("petra-orientation.npz")
dv, dc = read("petra.ply")
W = (dv + ori["offset"]) * ori["scale"] @ ori["basis"].T + ori["center"]
sk = cv2.SIFT_create(11000, contrastThreshold=0.016)
ref = cv2.imread("petra-photos/3.jpg")
kt, ft = sk.detectAndCompute(ref, None)
xyz = []
pix = []
p3d = []
for i, m in cs.items():
    im = cv2.imread(f"petra-photos/{i}.jpg")
    kp, ft0 = sk.detectAndCompute(im, None)
    good = [
        a
        for a, b in cv2.BFMatcher().knnMatch(ft0, ft, k=2)
        if a.distance < b.distance * 0.76
    ]
    pts = np.array([kp[g.queryIdx].pt for g in good])
    dest = np.array([kt[g.trainIdx].pt for g in good])
    q = W @ m["R"].T + m["t"]
    r = q @ m["K"].T
    uv = r[:, :2] / r[:, 2:]
    ij = np.rint(uv).astype(int)
    valid = (
        (q[:, 2] > 0)
        & (ij[:, 0] >= 0)
        & (ij[:, 0] < 1400)
        & (ij[:, 1] >= 0)
        & (ij[:, 1] < 1280)
    )
    ii = np.flatnonzero(valid)
    ii = ii[np.argsort(q[ii, 2])[::-1]]
    index = np.full((1280, 1400), -1, int)
    index[ij[ii, 1], ij[ii, 0]] = ii
    dist, nn = distance_transform_edt(index < 0, return_indices=True)
    hit = np.rint(pts).astype(int)
    ok = dist[hit[:, 1], hit[:, 0]] < 1.6
    n = index[nn[0, hit[ok, 1], hit[ok, 0]], nn[1, hit[ok, 1], hit[ok, 0]]]
    xyz.extend(W[n])
    pix.extend(dest[ok])
    p3d.extend(n)
xyz = np.array(xyz)
pix = np.array(pix)
ids = np.array(p3d)
val = ((pix[:, 0] // 110 + 2 * (pix[:, 1] // 90)) % 4) == 1
K = m["K"]
cv2.setRNGSeed(181)
ok, rv, tv, ins = cv2.solvePnPRansac(
    xyz[~val].astype("d"),
    pix[~val].astype("d"),
    K,
    None,
    iterationsCount=4000,
    reprojectionError=4,
    flags=cv2.SOLVEPNP_EPNP,
)
R = cv2.Rodrigues(rv)[0]


def uv(W):
    q = W @ R.T + tv.ravel()
    p = q @ K.T
    return p[:, :2] / p[:, 2:], q[:, 2]


a, z = uv(xyz)
err = np.linalg.norm(a - pix, axis=1)
print(
    "pose",
    len(xyz),
    len(ins),
    sum(val),
    np.round(np.percentile(err[val], [25, 50, 75]), 2),
    sum((err < 6) & val),
)


def test(fn):
    v, c = read(fn)
    wi = (v + ori["offset"]) * ori["scale"] @ ori["basis"].T + ori["center"]
    u, z = uv(wi)
    ij = np.rint(u).astype(int)
    ok = (
        (z > 0)
        & (ij[:, 0] >= 0)
        & (ij[:, 0] < 1400)
        & (ij[:, 1] >= 0)
        & (ij[:, 1] < 1280)
    )
    idx = np.flatnonzero(ok)
    idx = idx[np.argsort(z[idx])[::-1]]
    index = np.full((1280, 1400), -1, int)
    index[ij[idx, 1], ij[idx, 0]] = idx
    dist, nn = distance_transform_edt(index < 0, return_indices=True)
    index = index[nn[0], nn[1]]
    valid = (dist < 2) & (index >= 0)
    rr = c[index]
    rgb = ref[:, :, ::-1]
    Y, X = np.indices(valid.shape)
    test = valid & (((X // 110 + 2 * (Y // 90)) % 4) == 1)
    mae = np.abs(rr.astype(float) - rgb)[test].mean()
    zcol = rr.copy()
    zcol[~valid] = 20
    cv2.imwrite(fn + "-heldout.jpg", zcol[:, :, ::-1])
    return dict(
        pixels=int(test.sum()),
        mean_abs_rgb=float(mae),
        visible_projection_pixels=int(valid.sum()),
    )


out = {
    "training_cameras": [0, 1, 2, 4],
    "evaluation_camera": 3,
    "pnp_calibration_inliers": len(ins),
    "all_heldout_feature_candidates": int(val.sum()),
    "heldout_feature_candidates_under_6px": int(((err < 6) & val).sum()),
    "median_all_heldout_candidate_px": float(np.median(err[val])),
    "f": float(K[0, 0]),
    "R": R.tolist(),
    "t": tv.ravel().tolist(),
    "dense_stereo": test("petra.ply"),
    "combined": test("petra-photographic.ply"),
}
print(out)
Path("petra-photo-validation.json").write_text(json.dumps(out, indent=2))
