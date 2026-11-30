from pathlib import Path
from geo import *
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from experiments.reconstruction.surface_landmarks.survey_landmarks import save
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from views import view

unit = np.load("unit.npz")
base = np.load("clean-world.npz")
img = cv2.imread("high0.jpg")
m = rows[0]
yaw = np.rad2deg(
    np.arctan2((-0.00957 - m["lng"]) * 69300, (51.48284 - m["lat"]) * 111200)
)
W = 2000
H = 1406
s = W / 1280
src, _ = view(img, (0.5 + (yaw - m["heading"]) / 360) % 1, 17, 87, W, H)
src = src[:, :, ::-1].copy()
g = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)


def poly(pts):
    m = np.zeros((H, W), "uint8")
    cv2.fillPoly(m, [np.rint(np.array(pts) * W / 810).astype(int)], 1)
    return m > 0


hull = poly(
    [
        (292, 383),
        (309, 377),
        (348, 365),
        (382, 354),
        (403, 344),
        (424, 340),
        (465, 325),
        (503, 312),
        (551, 295),
        (603, 281),
        (632, 276),
        (643, 277),
        (653, 282),
        (658, 285),
        (657, 295),
        (653, 302),
        (619, 313),
        (568, 331),
        (480, 360),
        (381, 388),
        (313, 399),
        (300, 399),
        (297, 390),
    ]
)
deck = poly(
    [
        (292, 383),
        (324, 372),
        (343, 364),
        (369, 357),
        (398, 344),
        (413, 332),
        (438, 325),
        (450, 323),
        (457, 326),
        (482, 316),
        (519, 297),
        (557, 287),
        (584, 279),
        (604, 266),
        (625, 261),
        (643, 265),
        (661, 276),
        (655, 285),
        (614, 285),
        (550, 307),
        (456, 334),
        (371, 363),
    ]
)
rig = poly(
    [
        (238, 317),
        (267, 278),
        (252, 248),
        (278, 215),
        (291, 187),
        (320, 159),
        (339, 140),
        (338, 82),
        (370, 62),
        (411, 71),
        (417, 65),
        (456, 32),
        (466, 43),
        (467, 66),
        (506, 66),
        (510, 78),
        (498, 113),
        (527, 134),
        (548, 107),
        (557, 116),
        (600, 188),
        (678, 230),
        (677, 238),
        (633, 268),
        (616, 263),
        (574, 282),
        (548, 286),
        (517, 299),
        (504, 309),
        (476, 318),
        (452, 326),
        (447, 298),
        (429, 295),
        (425, 304),
        (414, 299),
        (397, 302),
        (385, 308),
        (375, 326),
        (358, 348),
        (352, 358),
        (311, 375),
        (281, 379),
        (270, 362),
        (301, 355),
        (309, 321),
    ]
)
# Photographed trees overlap the docked vessel. Mask the visible leaf canopies and skyline.
trees = (
    poly([(350, 358), (364, 325), (381, 311), (389, 313), (389, 348)])
    | poly(
        [
            (407, 310),
            (417, 298),
            (429, 305),
            (435, 298),
            (450, 299),
            (468, 311),
            (468, 324),
            (445, 332),
            (413, 342),
        ]
    )
    | poly(
        [
            (504, 308),
            (515, 278),
            (533, 265),
            (542, 268),
            (552, 263),
            (568, 271),
            (570, 283),
        ]
    )
)
deck &= ~trees
# Long bowsprit, rail, high flag stay and foredeck mounted rig. Each masked strip is visible in the primary photo.
bowsprit = poly([(480, 309), (669, 228), (678, 229), (675, 234), (495, 319)])
dark = g.astype(float) < cv2.GaussianBlur(g, (0, 0), 5).astype(float) - 8
sky = (src[:, :, 1].astype(float) - src[:, :, 0] < 15) & (g < 184)
rig &= ~trees
selected = (rig & dark & sky) | hull | (deck & ((g < 170) | dark)) | (bowsprit & dark)
yy, xx = np.nonzero(selected)
isc = hull[yy, xx] | deck[yy, xx]
typ = np.where(isc, 1, 0)
uv = np.stack([xx, yy], 1) / s
q = np.c_[(uv - [640, 450]) / f, np.ones(len(uv))] @ R[0]
d0 = base["h"]
d1 = base["r"]
traced = np.load("traced.npy")
anchors = np.r_[d1[::4], d0[::2]]


def estimate(world, uv, n=24):
    pix = project(world, R[0], C[0])
    nn = cKDTree(pix)
    dd, ii = nn.query(uv, k=n, workers=4)
    depth = (world - C[0]) @ R[0][2]
    w = 1 / (1 + dd) ** 1.5
    return np.sum(depth[ii] * w, axis=1) / w.sum(1), dd[:, 0]


depth = np.zeros(len(q))
near = depth.copy()
depth[isc], near[isc] = estimate(d0, uv[isc])
depth[~isc], near[~isc] = estimate(anchors, uv[~isc])
p = C[0] + q * depth[:, None]
# The reverse side remains uncaptured. Long unsupported stand-alone flag/yard pixels require a second camera's foreground.
cross = np.zeros(len(p), "u1")
for j in [1, 2, 4, 5]:
    im = cv2.imread(f"images/{j}.jpg")
    gg = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ink = gg.astype(float) < cv2.GaussianBlur(gg, (0, 0), 4).astype(float) - 10
    dist = distance_transform_edt(~ink)
    ij = np.rint(project(p, R[j], C[j])).astype(int)
    ok = (ij[:, 0] > 0) & (ij[:, 0] < 1280) & (ij[:, 1] > 0) & (ij[:, 1] < 900)
    cross[ok] += dist[ij[ok, 1], ij[ok, 0]] < 4
keep = isc | (near < 7) | ((cross >= 1) & (near < 26)) | ((cross >= 2) & (near < 49))
p = p[keep]
typ = typ[keep]
rgb = src[yy[keep], xx[keep]]
near = near[keep]
# Add only previously measured geometry hidden from the primary photo, carrying actual secondary view color.
# Camera range approaches the translucent rig from one side, so only keep parts with explicit secondary measurements.
basep = base["r"][::3]
bpix = np.rint(project(basep, R[0], C[0]) * s).astype(int)
good = (bpix[:, 0] >= 0) & (bpix[:, 0] < W) & (bpix[:, 1] >= 0) & (bpix[:, 1] < H)
good[good] &= rig[bpix[good, 1], bpix[good, 0]]
measured = basep[good]
nearest = cKDTree(p).query(measured, k=1, workers=4)[0]
measured = measured[(nearest > 0.14) & (nearest < 0.55)]
ip = np.rint(project(measured, R[0], C[0]) * s).astype(int)
dk, ij = distance_transform_edt(~(dark & rig), return_indices=True)
mc = src[ij[0, ip[:, 1], ip[:, 0]], ij[1, ip[:, 1], ip[:, 0]]]
allp = np.r_[p, measured]
allc = np.r_[rgb, mc]
scale = np.r_[np.where(typ > 0, 0.062, 0.043), np.full(len(measured), 0.053)]
unitp = ((allp - unit["p0"]) @ unit["basis"] - unit["offset"]) / unit["extent"]
nn = cKDTree(unitp).query(unitp, k=8, workers=4)[1]
dev = unitp[nn] - unitp[nn].mean(1)[:, None, :]
n = np.linalg.eigh(dev.transpose(0, 2, 1) @ dev)[1][:, :, 0]
save(Path("surface.ply"), unitp, n, allc / 255, scale / unit["extent"], 0.52)
np.savez_compressed(
    "surface-world.npz",
    h=p[typ > 0],
    hrgb=rgb[typ > 0],
    r=np.r_[p[typ == 0], measured],
    rrgb=np.r_[rgb[typ == 0], mc],
)
print(len(p), len(measured), int((typ > 0).sum()), int((typ == 0).sum()), flush=True)
