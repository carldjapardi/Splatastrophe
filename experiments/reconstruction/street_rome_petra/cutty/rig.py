from geo import *
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize_scalar
from experiments.reconstruction.surface_landmarks.survey_landmarks import save
from scipy.spatial import cKDTree

prev = np.load("ship-world.npz")
hp = prev["h"]
hc = prev["hrgb"]
dirs = P[0] - P[2]
dirs[2] = 0
dirs /= np.linalg.norm(dirs)
lateral = np.array([-dirs[1], dirs[0], 0])
vertical = np.array([0, 0, 1.0])
rng = np.random.default_rng(823)
ims = {}
dists = {}
nearest = {}
for j in ids:
    im = cv2.imread(f"images/{j}.jpg")[:, :, ::-1].copy()
    ims[j] = im
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    ink = (cv2.GaussianBlur(g, (0, 0), 3.5).astype(float) - g.astype(float) > 14) & (
        g < 145
    )
    dists[j], nearest[j] = distance_transform_edt(~ink, return_indices=True)


def pix(p, j):
    return np.rint(project(p, R[j], C[j])).astype(int)


def source(p, j):
    ij = pix(p, j)
    u = ij[:, 0].clip(0, 1279)
    v = ij[:, 1].clip(0, 899)
    near = nearest[j]
    return ims[j][near[0, v, u], near[1, v, u]]


def point_line_dist(pt, a, b):
    return (pt - a) @ np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)


# Hand traced Google photo 0; coordinates on its center crop with the archived 370,45 offset.
segments = {
    0: [
        (90, 249, 188, 249),
        (76, 293, 211, 291),
        (34, 357, 251, 350),
        (49, 393, 248, 385),
        (11, 456, 252, 437),
    ],
    1: [
        (167, 87, 271, 98),
        (159, 133, 282, 143),
        (124, 188, 327, 200),
        (95, 266, 363, 269),
        (110, 312, 387, 308),
        (96, 384, 381, 378),
    ],
    2: [
        (287, 65, 426, 70),
        (263, 201, 478, 193),
        (248, 245, 490, 234),
        (250, 315, 519, 306),
    ],
}
ps = []
colors = []
radii = []
markers = []
scores = []


def tube(a, b, r, j, source0=None):
    line = b - a
    length = np.linalg.norm(line)
    direction = line / length
    side = np.cross(direction, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    other = np.cross(direction, side)
    loc = np.arange(0, length + 0.022, 0.045)
    ds = np.linspace(0, 2 * np.pi, max(8, int(np.pi * r / 0.035)), endpoint=False)
    t, angle = np.meshgrid(loc, ds)
    p = (
        a
        + t.flatten()[:, None] * direction
        + r
        * (
            np.cos(angle.flatten())[:, None] * side
            + np.sin(angle.flatten())[:, None] * other
        )
    )
    # Sample visible source tones from the locally nearest real spar. Diameter is set by the reference image.
    q = a + loc[:, None] * direction
    rgb = source(q, j)
    ps.append(p)
    colors.append(np.tile(rgb, (len(ds), 1)))
    radii.append(np.full(len(p), 0.050))


for k, segs in segments.items():
    mb = P[k]
    mt = P[k + 3]
    dv = mt - mb
    tube(mb, mt, 0.22 if k != 1 else 0.27, 0)
    for ss in segs:
        a, b = np.array(ss).reshape(2, 2) + [370, 45]
        o = minimize_scalar(
            lambda t: abs(point_line_dist(project(mb + t * dv, R[0], C[0]), a, b)),
            bounds=(0, 1.025),
            method="bounded",
        )
        center = mb + o.x * dv
        best = None
        for angle in np.deg2rad(np.arange(-88, 89, 1.2)):
            dr = lateral * np.cos(angle) + dirs * np.sin(angle)
            # For each candidate yaw fit slight tilt to the directly traced line in source photo 0.
            n = np.cross(
                np.r_[(a - [640, 450]) / f, 1] @ R[0],
                np.r_[(b - [640, 450]) / f, 1] @ R[0],
            )
            dz = -(dr @ n) / n[2]
            dr = dr + [0, 0, dz]
            dr /= np.linalg.norm(dr)
            if abs(dr[2]) > 0.105:
                continue
            pa = project(center, R[0], C[0])
            pm = project(center + 0.1 * dr, R[0], C[0])
            unit = (pm - pa) / 0.1
            s0 = (a - pa) @ unit / (unit @ unit)
            s1 = (b - pa) @ unit / (unit @ unit)
            if max(abs(s0), abs(s1)) > 18 or min(abs(s0), abs(s1)) < 2:
                continue
            for _ in range(2):
                for j, s, tgt in [(0, s0, a), (1, s1, b)]:
                    q = project(center + s * dr, R[0], C[0])
                    qs = project(center + (s + 0.04) * dr, R[0], C[0])
                    grad = (qs - q) / 0.04
                    delta = (tgt - q) @ grad / (grad @ grad)
                    if j:
                        s1 += delta
                    else:
                        s0 += delta
            if max(abs(s0), abs(s1)) > 17:
                continue
            t = np.linspace(s0 * 0.90, s1 * 0.90, 52)
            t = t[abs(t) > 0.15 * max(abs(s0), abs(s1))]
            p = center + dr * t[:, None]
            err = []
            for j in [1, 2, 4, 5]:
                ij = pix(p, j)
                ok = (
                    (ij[:, 0] > 4)
                    & (ij[:, 0] < 1275)
                    & (ij[:, 1] > 4)
                    & (ij[:, 1] < 895)
                )
                if sum(ok) < 10:
                    continue
                u, v = ij[ok].T
                err.append(np.mean(np.minimum(dists[j][v, u], 8)))
            if len(err) < 2:
                continue
            score = np.median(sorted(err)[:3]) + 0.08 * abs(abs(s0) - abs(s1))
            if best is None or score < best[0]:
                best = score, center + s0 * dr, center + s1 * dr
        if best:
            score, a3, b3 = best
            scores.append(score)
            markers.append([k, *center, *a3, *b3])
            tube(a3, b3, 0.102 if o.x > 0.65 else 0.135, 0)
# Standing rigging picked from actual line segments in photo 0 and depth constrained against the measured mast/yard frames.
# Only keep lines joining two visible endpoints on the fitted rig for which other photos contain a contiguous streak.
frames = np.array(markers)
ends = np.concatenate([frames[:, 4:7], frames[:, 7:10], P[:6], frames[:, 1:4]])
links = []
for i, a in enumerate(ends):
    for j, b in enumerate(ends[:i]):
        length = np.linalg.norm(a - b)
        if length < 4 or length > 39 or abs(a[2] - b[2]) < 2.8:
            continue
        p = a + np.linspace(0.08, 0.92, 80)[:, None] * (b - a)
        scores1 = []
        for s in ids:
            ij = pix(p, s)
            ok = (ij[:, 0] > 0) & (ij[:, 0] < 1280) & (ij[:, 1] > 0) & (ij[:, 1] < 900)
            if sum(ok) < 60:
                continue
            u, v = ij[ok].T
            dd = dists[s][v, u]
            scores1.append(np.mean(dd < 1.65))
        if (
            len(scores1) > 2
            and scores1[0] > 0.74
            and sum(t > 0.61 for t in scores1) >= 3
        ):
            links.append((i, j))
            tube(a, b, 0.037, 0)
rpts = np.concatenate(ps)
rgb = np.concatenate(colors)
rad = np.r_[np.full(len(hp), 0.15), np.concatenate(radii)]
q = np.r_[hp, rpts]
rgb = np.r_[hc, rgb] / 255
unit = np.load("unit.npz")
u = ((q - unit["p0"]) @ unit["basis"] - unit["offset"]) / unit["extent"]
nn = cKDTree(u).query(u, k=9, workers=3)[1]
d = u[nn] - u[nn].mean(1)[:, None, :]
normal = np.linalg.eigh(d.transpose(0, 2, 1) @ d)[1][:, :, 0]
save(Path("clean.ply"), u, normal, rgb, rad / unit["extent"], 0.6)
np.savez_compressed(
    "clean-world.npz",
    h=hp,
    hrgb=hc,
    r=rpts,
    rrgb=np.rint(rgb[len(hp) :] * 255).astype("uint8"),
)
np.save("traced", frames)
print("yards", len(frames), "links", len(links), "scores", scores)
