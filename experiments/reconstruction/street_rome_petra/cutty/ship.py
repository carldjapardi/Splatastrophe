from geo import *
from scipy.ndimage import distance_transform_edt
from experiments.reconstruction.surface_landmarks.survey_landmarks import save
from scipy.spatial import cKDTree

hulls = {
    0: [
        (193, 251),
        (213, 245),
        (253, 229),
        (318, 212),
        (419, 180),
        (442, 182),
        (432, 198),
        (315, 227),
        (242, 250),
        (198, 262),
    ],
    1: [
        (157, 210),
        (208, 202),
        (275, 195),
        (380, 178),
        (539, 149),
        (539, 189),
        (390, 208),
        (265, 218),
        (169, 224),
    ],
    2: [
        (0, 276),
        (116, 258),
        (243, 243),
        (390, 215),
        (507, 191),
        (505, 205),
        (456, 222),
        (367, 241),
        (212, 272),
        (84, 291),
        (0, 302),
    ],
    4: [
        (0, 224),
        (102, 217),
        (243, 205),
        (333, 198),
        (411, 188),
        (405, 200),
        (347, 211),
        (232, 233),
        (100, 252),
        (0, 260),
    ],
    5: [
        (0, 205),
        (88, 219),
        (148, 239),
        (270, 264),
        (349, 276),
        (402, 282),
        (400, 297),
        (320, 295),
        (217, 283),
        (120, 268),
        (0, 249),
    ],
}
im = {}
mask = {}
ink = {}
inknear = {}
tex = {}
dink = {}
for j in ids:
    im[j] = cv2.imread(f"images/{j}.jpg")[:, :, ::-1].copy()
    g = cv2.cvtColor(im[j], cv2.COLOR_RGB2GRAY)
    m = np.zeros(g.shape, "uint8")
    cv2.fillPoly(m, [np.rint(np.array(hulls[j]) * sz).astype(int)], 1)
    mask[j] = m
    # Rigging is dark relative to immediately surrounding sky. Exclude silhouettes of cloud and trees.
    dark = g.astype("f") < cv2.GaussianBlur(g, (0, 0), 5).astype("f") - 13
    dark &= (g < 154) & (im[j][:, :, 1].astype("f") - im[j][:, :, 0] < 14)
    ink[j] = dark
    dink[j], ij = distance_transform_edt(~dark, return_indices=True)
    inknear[j] = im[j][ij[0], ij[1]]
p0 = P[1].copy()
p0[2] = 0
along = P[0] - P[2]
along[2] = 0
along /= np.linalg.norm(along)
lat = np.array([-along[1], along[0], 0])
z = np.array([0, 0, 1.0])
if np.mean((C[ids] - p0) @ lat) < 0:
    lat = -lat


def local(x, y, h):
    return p0 + x[..., None] * along + y[..., None] * lat + h[..., None] * z


def sample(p, j):
    xy = np.rint(project(p, R[j], C[j])).astype(int)
    good = (xy[:, 0] >= 0) & (xy[:, 0] < 1280) & (xy[:, 1] >= 0) & (xy[:, 1] < 900)
    x, y = xy[:, 0].clip(0, 1279), xy[:, 1].clip(0, 899)
    return x, y, good


xx, zz = np.meshgrid(np.arange(-32, 39, 0.10), np.arange(1.5, 12, 0.10))
x = xx.flatten()
h = zz.flatten()
best = np.full(len(x), -999.0)
bestcol = np.zeros((len(x), 3))
besty = np.zeros(len(x))
for y in np.arange(-1, 7.6, 0.11):
    p = local(x, np.full(len(x), y), h)
    hits = np.zeros(len(x))
    opp = hits.copy()
    cols = []
    vis = []
    for j in ids:
        u, v, good = sample(p, j)
        hit = good & (mask[j][v, u] > 0)
        rgb = im[j][v, u]
        opp += good
        hits += hit
        cols.append(rgb)
        vis.append(hit)
    cols = np.stack(cols, 1)
    vis = np.stack(vis, 1)
    valid = (hits >= 3) & (hits >= opp * 0.795)
    med = np.ma.median(
        np.ma.array(cols, mask=np.broadcast_to(~vis[:, :, None], cols.shape)), axis=1
    ).filled(0)
    dev = np.mean(np.abs(cols - med[:, None]), axis=2)
    dis = np.where(vis, dev, 0).sum(1) / np.maximum(1, hits)
    score = hits * 0.5 - dis * 0.15 + y * 0.40
    take = valid & (score > best)
    best[take] = score[take]
    besty[take] = y
    bestcol[take] = med[take]
ok = best > -998
hpts = local(x[ok], besty[ok], h[ok])
hrgb = bestcol[ok]
print("hull", len(hpts), flush=True)
# Three independently triangulated mast axes provide measurable depth for fine spars and rigging.
# Use a source only for each pixel's observed surface color; enforce matching ink across three other photo directions.
rng = np.random.default_rng(361)
rp = []
rc = []
source_counts = {}
yp = []
for j in [2, 4, 0, 5, 1]:
    for k in range(3):
        b = P[k]
        top = P[k + 3]
        uvb = project(b, R[j], C[j])
        uvt = project(top, R[j], C[j])
        umin = max(0, int(min(uvb[0], uvt[0]) - 310))
        umax = min(1280, int(max(uvb[0], uvt[0]) + 310))
        vmin = max(0, int(uvt[1] - 8))
        vmax = min(900, int(uvb[1] - 4))
        yy, xx = np.nonzero(ink[j][vmin:vmax, umin:umax])
        u = xx + umin
        v = yy + vmin
        ray = np.stack([(u - 640) / f, (v - 450) / f, np.ones(len(v))], 1) @ R[j]
        score = np.full(len(u), 1e6)
        out = np.zeros((len(u), 3))
        cl = im[j][v, u]
        axis0 = (b - p0) @ along
        cutoff = 23 if k == 1 else 19
        for depth in np.arange(-13, 13.01, 0.4):
            # Candidate points intersect a plane parallel to the mean promenade camera view at the measured mast depth.
            fw = b - C[j]
            fw[2] = 0
            fw /= np.linalg.norm(fw)
            t = ((b - C[j]) @ fw + depth) / (ray @ fw)
            p = C[j] + t[:, None] * ray
            rel = p - b
            dc = (rel @ along) ** 2 / 13**2 + (rel @ lat) ** 2 / 15**2
            zz = p[:, 2]
            allow = (dc < 1) & (zz > b[2] + 0.4) & (zz < top[2] + 0.5)
            ds = []
            matches = []
            for l in ids:
                if l == j:
                    continue
                a, vv, vs = sample(p, l)
                dd = dink[l][vv, a]
                ds.append(np.where(vs, dd, 17))
                matches.append(vs & (dd < 4.0))
            ds = np.sort(np.stack(ds, 1), axis=1)
            m = np.sum(np.stack(matches, 1), 1)
            s = (
                ds[:, 0] * 0.32
                + ds[:, 1] * 0.42
                + ds[:, 2] * 0.28
                + np.abs(depth) * 0.035
                + dc * 1.6
            )
            okk = allow & (m >= 3) & (s < score) & (ds[:, 1] < 2.1)
            score[okk] = s[okk]
            out[okk] = p[okk]
        keep = score < 2.80
        rp.extend(out[keep])
        rc.extend(cl[keep])
        source_counts[(j, k)] = int(keep.sum())
print("rig raw", len(rp), source_counts, flush=True)
rp = np.array(rp)
rc = np.array(
    rc
)  # retain points from elected real sky silhouettes in multiple independent views
key = np.floor(rp / 0.12).astype(int)
_, ii = np.unique(key, axis=0, return_index=True)
rp = rp[ii]
rc = rc[ii]
# Exclude dense leaf canopy along the ground where forward projection catches tree texture below the cross-yards.
taper = (rp[:, 2] > 12) | (
    np.min([np.linalg.norm(rp[:, :2] - p[:2], axis=1) for p in P[:3]], axis=0) < 2.2
)
rp = rp[taper]
rc = rc[taper]
pts = np.r_[hpts, rp]
rgb = np.r_[hrgb, rc] / 255
np.savez_compressed("ship-world.npz", h=hpts, hrgb=hrgb, r=rp, rrgb=rc)
axisout = np.stack([along, lat, z], 1)
q = (pts - p0) @ axisout
offset = (q.min(0) + q.max(0)) / 2
offset[2] = q[:, 2].min()
extent = np.ptp(q, axis=0).max()
q = (q - offset) / extent
nn = cKDTree(q).query(q, k=9, workers=3)[1]
dev = q[nn] - q[nn].mean(1)[:, None, :]
n = np.linalg.eigh(dev.transpose(0, 2, 1) @ dev)[1][:, :, 0]
sigma = np.r_[np.full(len(hpts), 0.16 / extent), np.full(len(rp), 0.12 / extent)]
save(Path("ship.ply"), q, n, rgb, sigma, 0.6)
np.savez("unit.npz", basis=axisout, offset=offset, extent=extent, p0=p0)
