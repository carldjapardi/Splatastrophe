from register import *
from scipy.spatial import cKDTree
from scipy.optimize import minimize

area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
rng = np.random.default_rng(43)
use = mats == 9
id = rng.choice(
    np.flatnonzero(use), 20000, p=area[use].astype(float) / area[use].sum(dtype=float)
)
b = rng.random((len(id), 2))
b[b.sum(1) > 1] = 1 - b[b.sum(1) > 1]
mp = np.einsum("ij,ijk->ik", np.c_[1 - b.sum(1), b], tri[id])[:, :2]
mp = np.unique((mp / 1.3).astype(int), axis=0) * 1.3
osm = []
for xy, tags in ways:
    if tags.get("building") != "ruins":
        continue
    for a, b in zip(xy[:-1], xy[1:]):
        osm.extend(np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.8))))
osm = np.array(osm)
print(
    "ranges",
    np.percentile(mp, [5, 50, 95], axis=0),
    np.percentile(osm, [5, 50, 95], axis=0),
)
mean = mp.mean(0)
origin = osm.mean(0)


def rotate(deg, sign=1):
    rad = np.deg2rad(deg)
    return np.array(
        [[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]]
    ) * np.array([[sign], [1]])


# Exhaustive normalized convolution match with independent rough scale sweep.
canvas = np.zeros((500, 500), "f")
mpp = 1.8


def pix(q):
    return np.round(q / mpp + 250).astype("i")


x, y = pix(osm).T
canvas[y, x] = 1
canvas = cv2.GaussianBlur(canvas, (0, 0), 2.4)
best = []
for sign in [1, -1]:
    for a in range(0, 360, 4):
        for scale in [0.78, 0.9, 1.0, 1.1, 1.22]:
            q = (mp - mean) @ rotate(a, sign) * scale
            pp = pix(q)
            low = pp.min(0)
            high = pp.max(0)
            u, v = (pp - low).T
            im = np.zeros((high[1] - low[1] + 1, high[0] - low[0] + 1), "f")
            im[v, u] = 1
            im = cv2.GaussianBlur(im, (0, 0), 1.6)
            res = cv2.matchTemplate(canvas, im, cv2.TM_CCORR_NORMED)
            _, score, _, pos = cv2.minMaxLoc(res)
            tran = (np.array(pos) - low) * mpp
            best.append((score, [a, scale, *tran], sign))
best.sort(reverse=True)
tree = cKDTree(osm)
sub = mp[::2]


def loss(p, sign):
    a, scale, x, y = p
    q = (sub - mean) @ rotate(a, sign) * scale + [x, y]
    dist = tree.query(q)[0]
    return np.minimum(dist, 9).mean()


fit = []
for _, p, sign in best[:6]:
    res = minimize(
        loss,
        p,
        args=(sign,),
        method="Nelder-Mead",
        options={"maxiter": 550, "xatol": 0.002},
    )
    fit.append((res.fun, res.x.tolist(), sign))
fit.sort()
err, p, sign = fit[0]
print("fit", err, p, sign)
a, scale, x, y = p
final = (mp - mean) @ rotate(a, sign) * scale + [x, y]
dist = tree.query(final)[0]
print(np.percentile(dist, [25, 50, 75, 90]), np.mean(dist < 3))
rec = dict(
    origin_lonlat=ref,
    meters_per_degree=metric,
    source_center=mean.tolist(),
    rotation_degrees=a,
    scale=scale,
    sign=sign,
    translation=[x, y],
    osm_ruins_edge_median_m=float(np.median(dist)),
    fraction_within_3m=float(np.mean(dist < 3)),
)
(d / "registration.json").write_text(json.dumps(rec, indent=2))
o = np.zeros((680, 680, 3), "uint8")
for q, c in [(osm, [255, 181, 51]), (final, [55, 225, 200])]:
    p = np.rint(q * [1.8, -1.8] + [340, 340]).astype(int)
    ok = (p.min(1) >= 0) & (p.max(1) < 680)
    o[p[ok, 1], p[ok, 0]] = c
Image.fromarray(o).save(d / "plan-match.png")
