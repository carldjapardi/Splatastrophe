from romealign import *
from scipy.optimize import least_squares
from scipy.ndimage import minimum_filter, maximum_filter
from plyfile import PlyData, PlyElement

# Matched current outer-wall silhouette breaks, lintels and aperture feet, sampled in 550px review pairs.
ties = {
    0: [
        (113, 160, 110, 199),
        (141, 154, 142, 195),
        (171, 151, 176, 193),
        (207, 146, 216, 190),
        (246, 144, 254, 191),
        (282, 146, 291, 192),
        (127, 64, 108, 104),
        (159, 57, 137, 90),
        (273, 37, 278, 70),
        (431, 70, 426, 99),
        (493, 102, 492, 131),
        (87, 361, 84, 364),
        (270, 369, 269, 359),
        (460, 359, 459, 338),
    ],
    1: [
        (400, 124, 360, 157),
        (439, 129, 405, 161),
        (469, 133, 450, 170),
        (416, 19, 458, 60),
        (363, 5, 402, 39),
        (489, 62, 502, 80),
        (29, 79, 42, 97),
        (83, 365, 97, 366),
        (240, 369, 250, 366),
        (440, 368, 446, 374),
        (215, 302, 220, 292),
        (344, 302, 344, 291),
    ],
    2: [
        (163, 195, 137, 213),
        (171, 207, 145, 229),
        (287, 197, 278, 222),
        (311, 176, 299, 202),
        (415, 182, 415, 213),
        (429, 201, 432, 240),
        (445, 190, 450, 221),
        (499, 213, 513, 244),
        (110, 216, 92, 229),
        (300, 239, 300, 270),
        (326, 239, 325, 272),
        (102, 345, 92, 335),
        (209, 350, 205, 349),
        (472, 350, 475, 363),
    ],
    3: [
        (82, 195, 58, 222),
        (92, 202, 68, 236),
        (179, 178, 155, 217),
        (201, 155, 181, 195),
        (328, 151, 326, 193),
        (342, 167, 338, 209),
        (368, 168, 363, 218),
        (377, 154, 374, 198),
        (469, 178, 476, 218),
        (499, 195, 507, 238),
        (219, 218, 227, 272),
        (250, 219, 264, 275),
        (280, 222, 298, 275),
        (80, 353, 68, 347),
        (295, 361, 295, 362),
    ],
}
fits = {}
records = {}
for j in range(4):
    idx = np.load(f"rome-initial{j}.npy")
    t = np.array(ties[j], float)
    sxy = np.rint(t[:, :2] * 700 / 550).astype(int)
    world = []
    for x, y in sxy:
        if idx[y, x] < 0:
            r0 = max(0, y - 14)
            c0 = max(0, x - 14)
            aidx = idx[r0 : y + 15, c0 : x + 15]
            yi, xi = np.where(aidx >= 0)
            k = np.argmin((xi + c0 - x) ** 2 + (yi + r0 - y) ** 2)
            n = aidx[yi[k], xi[k]]
        else:
            n = idx[y, x]
        world.append(v[n])
    world = np.array(world)
    obs = t[:, 2:] * 1400 / 550
    valid = np.arange(len(t)) % 4 == 1

    def proj(vv, d):
        R = Rotation.from_rotvec(d[:3]).as_matrix() @ R0[j]
        C = C0[j] + d[3:6]
        q = (vv - C) @ R.T
        return q[:, :2] / np.maximum(q[:, 2:], 1e-7) * K[0, 0] * np.exp(d[6]) + [
            700,
            640,
        ], q[:, 2]

    def error(d):
        pred, _ = proj(world[~valid], d)
        return np.r_[(pred - obs[~valid]).ravel(), d[:3] * 15, d[3:6] * 350, d[6] * 45]

    optim = least_squares(
        error,
        np.zeros(7),
        bounds=([-0.24] * 3 + [-0.08] * 3 + [-0.28], [0.24] * 3 + [0.08] * 3 + [0.28]),
        loss="soft_l1",
        f_scale=5,
    )
    d = optim.x
    pix, dep = proj(v, d)
    pred, _ = proj(world, d)
    res = np.linalg.norm(pred - obs, axis=1)
    fits[j] = (pix, dep, C0[j] + d[3:6])
    records[j] = dict(
        fitted=len(t) - int(valid.sum()),
        held_points=int(valid.sum()),
        median_training=float(np.median(res[~valid])),
        median_heldout=float(np.median(res[valid])),
        reprojection_all_1400=res.tolist(),
        delta_pose=d.tolist(),
    )
    print(
        j, records[j]["median_training"], records[j]["median_heldout"], np.round(d, 3)
    )
# The fourth station is excluded from reconstruction and evaluated afterwards.
radLocal = np.stack([(v[:, :2] - mc) @ mx / mr[0], (v[:, :2] - mc) @ my / mr[1]], 1)
radius = np.linalg.norm(radLocal, axis=1)
angle = np.arctan2(radLocal[:, 1], radLocal[:, 0])
aidx = np.clip(((angle + np.pi) * 180 / (2 * np.pi)).astype(int), 0, 179)
zi = np.clip(((v[:, 2] - 0.064) * 140).astype(int), 0, 59)
lut = np.zeros((180, 60), "f")
np.maximum.at(lut, (aidx, zi), radius)
lut = maximum_filter(lut, (3, 3), mode="wrap")
shell = (radius > lut[aidx, zi] - 0.088) & (radius > 0.67) & (v[:, 2] > 0.080)
# Areas with visitors/trees/signs are excluded using original photo pixel coordinates; ends
# with uncertain silhouette are conservatively inside the georegistered projected opening.
photo_region = [
    [
        (43, 170),
        (70, 125),
        (128, 95),
        (233, 76),
        (304, 75),
        (408, 94),
        (486, 128),
        (514, 170),
        (535, 314),
        (488, 329),
        (394, 345),
        (117, 353),
        (40, 356),
    ],
    [
        (10, 150),
        (67, 81),
        (163, 45),
        (258, 31),
        (351, 36),
        (441, 60),
        (462, 69),
        (524, 103),
        (545, 192),
        (543, 333),
        (481, 352),
        (455, 349),
        (408, 356),
        (125, 351),
        (71, 345),
        (35, 323),
    ],
    [
        (94, 239),
        (137, 218),
        (145, 234),
        (279, 228),
        (303, 207),
        (414, 218),
        (434, 245),
        (451, 225),
        (506, 247),
        (524, 303),
        (500, 319),
        (480, 326),
        (469, 348),
        (344, 327),
        (320, 310),
        (280, 311),
        (253, 319),
        (211, 310),
        (117, 321),
        (92, 325),
    ],
    [
        (58, 234),
        (159, 220),
        (184, 198),
        (324, 198),
        (342, 216),
        (360, 224),
        (377, 203),
        (500, 238),
        (522, 293),
        (512, 307),
        (475, 312),
        (363, 317),
        (200, 309),
        (95, 313),
        (59, 296),
    ],
]
c0 = c.astype("f") / 255
weighted = np.zeros_like(c0)
total = np.zeros(len(v), "f")
skies = np.zeros(len(v), "f")
best = total.copy()
validviews = {}


def sampled(j):
    pix, z, eye = fits[j]
    ij = np.rint(pix).astype(int)
    ok = (
        (z > 0.02)
        & (ij[:, 0] >= 0)
        & (ij[:, 0] < 1400)
        & (ij[:, 1] >= 0)
        & (ij[:, 1] < 1280)
        & shell
    )
    ids = np.flatnonzero(ok)
    pz = np.full((1280, 1400), np.inf, "f")
    np.minimum.at(pz, (ij[ids, 1], ij[ids, 0]), z[ids])
    pz = minimum_filter(pz, size=5)
    ok[ids] &= z[ids] < pz[ij[ids, 1], ij[ids, 0]] + 0.012
    m = np.zeros((1280, 1400), "u1")
    cv2.fillPoly(m, [np.rint(np.array(photo_region[j]) * 1400 / 550).astype(int)], 255)
    ids = np.flatnonzero(ok)
    ok[ids] &= m[ij[ids, 1], ij[ids, 0]] > 0
    outward = v[:, :2] - mc
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-8)
    ray = eye[:2] - v[:, :2]
    ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-8)
    front = (outward * ray).sum(1)
    ok &= front > 0.38
    ids = np.flatnonzero(ok)
    im = cv2.imread(f"rome-photos/{j}.jpg")[:, :, ::-1]
    rgb = im[ij[ids, 1], ij[ids, 0]] / 255
    w = np.clip((front[ids] - 0.38) / 0.50, 0, 1) ** 0.65
    return ids, rgb, w, ij


for j in [0, 1, 2]:
    ids, rgb, w, ij = sampled(j)
    weighted[ids] += rgb * w[:, None]
    total[ids] += w
    best[ids] = np.maximum(best[ids], w)
    # retain native geometry around deep recesses; sky sampled through top-tier apertures
    # is left on its recorded prior surface rather than painted across an opening.
    sky = (
        (rgb[:, 2] - rgb[:, 0] > 0.025)
        & (rgb[:, 2] - rgb[:, 1] > 0.006)
        & (rgb.min(1) > 0.50)
    )
    skies[ids] += sky * w
records["observed_per_source"] = [int(len(sampled(j)[0])) for j in [0, 1, 2]]
mix = np.clip(best * 1.1, 0, 0.95)
mix[skies > total * 0.65] = 0
rgb = (
    c0 * (1 - mix[:, None]) + weighted / np.maximum(total[:, None], 1e-8) * mix[:, None]
)
# Discard research mesh triangles reaching beneath the amphitheatre's footings.
keep = v[:, 2] > 0.075
raw = PlyData.read("rome-base.ply")["vertex"].data.copy()
for k in range(3):
    raw[f"f_dc_{k}"] = (rgb[:, k] - 0.5) / 0.28209479
PlyData([PlyElement.describe(raw[keep], "vertex")]).write("colosseum.ply")
ids, held, w, ij = sampled(3)
matched = (mix[ids] > 0.45) & (w > 0.60) & keep[ids]
r = ids[matched]
before = np.mean(np.abs(c0[r] - held[matched])) * 255
after = np.mean(np.abs(rgb[r] - held[matched])) * 255
records["evaluation"] = dict(
    photo_splats=int((mix > 0.05).sum()),
    exported=int(keep.sum()),
    heldout_station_3_overlap_samples=int(matched.sum()),
    baseline_mae=float(before),
    candidate_mae=float(after),
)
print(records["evaluation"])
Path("colosseum-validation.json").write_text(json.dumps(records, indent=2))
