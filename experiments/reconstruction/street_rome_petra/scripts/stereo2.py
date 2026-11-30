import cv2, numpy as np, json, itertools

cv2.setNumThreads(3)
cams = json.load(open("petra-cameras.json"))
sparse = np.load("petra-sparse.npz")["xyz"]
cams = {int(k[0]): {k: np.array(v) for k, v in d.items()} for k, d in cams.items()}
polys = {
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
W, H = 1400, 1280
mask0 = {}
im = {}
for i in cams:
    im[i] = cv2.imread(f"petra-photos/{i}.jpg")
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.rint(np.array(polys[i]) * W / 420).astype(int)], 255)
    mask0[i] = m


def rect(a, b):
    C1 = -a["R"].T @ a["t"]
    C2 = -b["R"].T @ b["t"]
    base = C2 - C1
    baseline = np.linalg.norm(base)
    x = base / baseline
    q = a["world"]
    ij = np.clip(np.rint(a["uv"]).astype(int), [0, 0], [W - 1, H - 1])
    q = q[mask0[next(n for n in cams if cams[n] is a)][ij[:, 1], ij[:, 0]] > 0]
    z = np.median(q, axis=0) - (C1 + C2) / 2
    z -= x * (x @ z)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    new = np.stack([x, y, z])
    cam1 = (q - C1) @ new.T
    cam2 = (q - C2) @ new.T
    both = np.concatenate((cam1, cam2))
    unit = both[:, :2] / both[:, 2:]
    lo, hi = np.percentile(unit, [3, 97], axis=0)
    f = min(1150, 1180 / max(0.2, hi[0] - lo[0]), 1080 / max(0.2, hi[1] - lo[1]))
    center = (lo + hi) / 2
    cx = W / 2 - f * center[0]
    cy = H / 2 - f * center[1]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    p1 = np.c_[K, np.zeros(3)]
    p2 = p1.copy()
    p2[0, 3] = -f * baseline
    Q = np.array(
        [[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, f], [0, 0, 1 / baseline, 0.0]]
    )
    return new @ a["R"].T, new @ b["R"].T, p1, p2, Q


clouds = []
colors = []
pairs = []
for i, j in itertools.combinations(sorted(cams), 2):
    a, b = cams[i], cams[j]
    r1, r2, p1, p2, q = rect(a, b)
    if abs(p2[1, 3]) > abs(p2[0, 3]):
        print("skip vertical", i, j)
        continue

    def remap(i, r, p):
        mp = cv2.initUndistortRectifyMap(cams[i]["K"], None, r, p, (W, H), cv2.CV_32FC1)
        return cv2.remap(im[i], *mp, cv2.INTER_LINEAR), cv2.remap(
            mask0[i], *mp, cv2.INTER_NEAREST
        )

    u, m1 = remap(i, r1, p1)
    v, m2 = remap(j, r2, p2)
    # Limit disparity search to the registered depths surrounding the carved rock.
    wx = a["world"]
    uv = a["uv"]
    pp = np.clip(np.rint(uv).astype(int), [0, 0], [W - 1, H - 1])
    wx = wx[mask0[i][pp[:, 1], pp[:, 0]] > 0]
    d3 = (wx @ a["R"].T + a["t"]) @ r1.T
    disp = -p2[0, 3] / d3[:, 2]
    bounds = np.percentile(disp, [1, 99])
    dmin = int(np.floor(min(bounds) - 6))
    nd = int(np.ceil((max(bounds) + 7 - dmin) / 16)) * 16
    if nd <= 0 or nd > 800:
        print("bad disparity", i, j, nd)
        continue

    def match(a, b, minimum):
        alg = cv2.StereoSGBM_create(
            minDisparity=minimum,
            numDisparities=nd,
            blockSize=5,
            P1=8 * 3 * 25,
            P2=32 * 3 * 25,
            disp12MaxDiff=1,
            preFilterCap=31,
            uniquenessRatio=7,
            speckleWindowSize=90,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        return alg.compute(a, b).astype("f") / 16

    D = match(u, v, dmin)
    Dr = match(v, u, -dmin - nd)
    y, x = np.indices((H, W))
    xr = np.rint(x - D).astype(int)
    clip = np.clip(xr, 0, W - 1)
    ok = (
        (m1 > 0)
        & (xr >= 0)
        & (xr < W)
        & (m2[y, clip] > 0)
        & (D > dmin - 1)
        & (Dr[y, clip] > -dmin - nd - 1)
        & (abs(D + Dr[y, clip]) < 1.0)
    )
    c3 = cv2.reprojectImageTo3D(D, q)
    world = (c3[ok] @ r1 - a["t"]) @ a["R"]
    color = u[ok][:, ::-1]
    # Cross check against image data and keep only near-facade depths supported by the sparse survey.
    diff = np.abs(u.astype(float) - v[y, clip].astype(float)).mean(2)[ok]
    retain = (diff < 35) & np.isfinite(world).all(1) & (c3[ok, 2] > 0)
    world = world[retain]
    color = color[retain]
    print(i, j, len(world), dmin, nd, flush=True)
    clouds.append(world)
    colors.append(color)
    pairs.append(np.tile([i, j], (len(world), 1)))
np.savez_compressed(
    "petra-dense-custom.npz",
    xyz=np.concatenate(clouds),
    rgb=np.concatenate(colors),
    pair=np.concatenate(pairs),
)
