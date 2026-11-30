import os
from cam import *
from scipy.ndimage import minimum_filter, gaussian_filter, distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pathlib import Path
import hashlib

a = np.load(d / "scene.npz")
p = a["p"]
n = a["n"]
radius = a["radius"]
old = a["c"].astype("f")
cut = int(a["cut"])
ti = np.arange(len(p)) >= cut


def correction(xy):
    return 139 * np.exp(
        -(((xy[:, 0] + 33) / 175) ** 2 + ((xy[:, 1] - 902) / 190) ** 2)
    ) + 57 * np.exp(-(((xy[:, 0] + 159) / 75) ** 2 + ((xy[:, 1] - 272) / 85) ** 2))


q = p[cut:]
xy = q[:, :2]
q[:, 2] += correction(xy)
n0 = n[cut:]
sx = -n0[:, 0] / n0[:, 2] + (correction(xy + [1, 0]) - correction(xy - [1, 0])) / 2
sy = -n0[:, 1] / n0[:, 2] + (correction(xy + [0, 1]) - correction(xy - [0, 1])) / 2
nn = np.c_[-sx, -sy, np.ones(len(sx))]
n[cut:] = nn / np.linalg.norm(nn, axis=1)[:, None]
photos = Path(os.environ.get("MACHU_PHOTOS", "/tmp/photo-catalog/machu-picchu"))
sitecams = [json.loads((photos / f"v{i:02}.json").read_text()) for i in range(4)]
ims = [
    np.array(Image.open(photos / f"v{i:02}.jpg").convert("RGB")).astype("f")
    for i in range(4)
]


# Color references traced on the daytime photo: lawn, load-bearing blocks and
# exposed terrace retainers have visibly different distributions.
def rect(im, regions):
    return np.concatenate(
        [im[y : y + h, x : x + w].reshape(-1, 3) for x, y, w, h in regions]
    )


grass = np.median(
    rect(ims[2], [(490, 558, 40, 31), (512, 571, 28, 37), (420, 574, 23, 20)]), axis=0
)
wall = np.median(
    rect(ims[1], [(197, 339, 163, 34), (40, 350, 71, 33), (77, 472, 100, 24)]), axis=0
)
masonry = np.median(rect(ims[3], [(95, 130, 151, 110), (282, 310, 150, 170)]), axis=0)
# Satellite hue stabilized against locally measured surface spectra, retaining
# geographic reflectance variations and terrain relief from the observed data.
sat = old[cut:]
bright = sat @ np.array([0.2126, 0.7152, 0.0722])
p10, p90 = np.percentile(bright, [8, 92])
v = np.clip((bright - p10) / (p90 - p10), 0, 1)
forest = rect(ims[0], [(300, 405, 40, 45), (341, 420, 41, 55), (96, 492, 42, 47)])
forest_med = np.median(forest, axis=0)
terrain = forest_med[None, :] * (0.64 + v[:, None] * 0.84)
# Limit chromatic satellite anomalies in steep mountain shadow while retaining
# measured spectral variation within each terrain pixel.
chrom = sat - sat.mean(1)[:, None]
chrom -= np.median(chrom, axis=0)
terrain += np.clip(chrom, -12, 12) * 0.65
color = np.zeros_like(old)
color[cut:] = terrain
grasslike = (old[:, 1] > old[:, 0] * 1.04) & ~ti
for mask, med in [
    (np.arange(len(p)) < 940000, masonry),
    ((np.arange(len(p)) >= 940000) & ~grasslike & ~ti, wall),
    (grasslike, grass),
]:
    lum = old[mask].mean(1)
    photo = med[None, :] * (lum / np.median(lum))[:, None]
    color[mask] = photo
# View 0 directly observes both peaks. Fit pitch, yaw, and eye elevation at
# the station coordinates, retaining its measured focal length.
root = np.array([-72.54524, -13.16343])
factor = np.array([108350, 110650])
camera_xy = (
    np.array([sitecams[0]["camera"]["lng"], sitecams[0]["camera"]["lat"]]) - root
) * factor
W = np.array([[-33, 902, 293], [-159, 272, 79]], float)
target = np.array([[390, 338], [115, 454]])


def cam(t):
    return dict(
        eye=[*camera_xy, t[2]],
        az=t[0],
        pitch=t[1],
        f=sitecams[0]["focal"],
        cx=384,
        cy=384,
    )


def res(t):
    return np.r_[(project(W, cam(t))[0] - target).ravel(), (t[2] - 70) * 0.025]


fit = least_squares(res, [-3, 8, 68])
day = cam(fit.x)
(d / "day-camera.json").write_text(json.dumps(day, indent=2))
uv, z = project(p, day)
u, v = uv.T
ij = np.rint(uv).astype(int)
ix = np.clip(ij[:, 0], 0, 767)
iy = np.clip(ij[:, 1], 0, 767)
ok = (z > 1) & (u >= 0) & (u < 767) & (v >= 0) & (v < 767)
ids = np.flatnonzero(ok)
depth = np.full((768, 768), np.inf, "f")
np.minimum.at(depth, (iy[ids], ix[ids]), z[ids])
depth = minimum_filter(depth, 3)
seen = ok & (z < depth[iy, ix] + np.maximum(1.0, z * 0.014))
ridge = np.interp(
    np.arange(768),
    [
        0,
        35,
        77,
        106,
        124,
        145,
        158,
        182,
        203,
        230,
        263,
        305,
        336,
        370,
        390,
        411,
        430,
        452,
        483,
        520,
        543,
        590,
        650,
        718,
        767,
    ],
    [
        586,
        516,
        468,
        454,
        452,
        461,
        486,
        532,
        514,
        500,
        461,
        407,
        372,
        344,
        338,
        340,
        354,
        397,
        440,
        455,
        477,
        478,
        500,
        520,
        554,
    ],
)
foot = np.interp(
    np.arange(768),
    [0, 60, 100, 150, 192, 248, 322, 387, 448, 556, 645, 767],
    [624, 590, 570, 560, 542, 552, 565, 573, 585, 605, 632, 683],
)
see = seen & ti
sky = np.full(768, np.inf)
np.minimum.at(sky, ix[see], v[see])
finite = np.isfinite(sky)
sky = gaussian_filter(np.interp(np.arange(768), np.flatnonzero(finite), sky[finite]), 2)
mapuv = uv.copy()
mapuv[:, 1] += (ridge[ix] - sky[ix]) * np.clip(
    (foot[ix] - v) / np.maximum(foot[ix] - sky[ix], 10), 0, 1
)


def original(q):
    h0 = sitecams[0]["heading"]
    pi = np.deg2rad(sitecams[0]["pitch"])
    f = sitecams[0]["focal"]
    xx = (q[:, 0] - 383.5) / f
    yy = -(q[:, 1] - 383.5) / f
    du = yy * np.cos(pi) + np.sin(pi)
    fw = np.cos(pi) - yy * np.sin(pi)
    manifest = json.load(open(d / "day/manifest.json"))
    rec = next(t for t in manifest["panoramas"] if t["stations"] == ["0"])
    im = cv2.imread(str(d / "day" / (rec["name"] + ".jpg")))[:, :, ::-1]
    h, w = im.shape[:2]
    x = (
        (np.deg2rad(h0 - rec["camera"]["heading"]) + np.arctan2(xx, fw)) / (2 * np.pi)
        + 0.5
    ) * w - 0.5
    y = (0.5 - np.arctan2(du, np.hypot(xx, fw)) / np.pi) * h - 0.5
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    dx = (x - x0)[:, None]
    dy = (y - y0)[:, None]
    return (1 - dy) * (
        (1 - dx) * im[y0 % h, x0 % w] + dx * im[y0 % h, (x0 + 1) % w]
    ) + dy * ((1 - dx) * im[(y0 + 1) % h, x0 % w] + dx * im[(y0 + 1) % h, (x0 + 1) % w])


hill = see & (mapuv[:, 1] > ridge[ix] + 2) & (mapuv[:, 1] < foot[ix] - 3)
ids = np.flatnonzero(hill)
raw = original(mapuv[ids])
weight = np.clip((foot[ix[ids]] - mapuv[ids, 1]) / 15, 0, 1) * np.clip(
    (mapuv[ids, 1] - ridge[ix[ids]]) / 5, 0, 1
)
color[ids] += weight[:, None] * (raw - color[ids])
# Ground-photo projection at the ruins. Accept only physically seen surfaces
# behind the foreground wall and choose stone/grass-compatible observed colors.
city = (
    seen
    & ~ti
    & (v > foot[ix] + 3)
    & (
        v
        < np.interp(
            u,
            [0, 185, 275, 352, 450, 585, 685, 768],
            [693, 668, 642, 638, 639, 643, 659, 689],
        )
    )
)
ids = np.flatnonzero(city)
raw = original(uv[ids])
guide = cv2.GaussianBlur(ims[0], (0, 0), 3)[iy[ids], ix[ids]]
chromatic = guide.max(1) - guide.min(1)
grassgood = (
    (guide[:, 1] > guide[:, 2] * 1.10)
    & (guide[:, 0] < guide[:, 1] * 1.13)
    & grasslike[ids]
)
stonegood = (chromatic < 47) & ~grasslike[ids]
valid = (grassgood | stonegood) & (guide.mean(1) > 35) & (guide.mean(1) < 180)
chosen = ids[valid]
color[chosen] = (
    color[chosen] * 0.32
    + guide[valid] * 0.68
    + np.clip(raw[valid] - guide[valid], -45, 45) * 0.76
)
# Locally sampled satellite brightness modulates turf, instead of a repeated
# image swatch. Directional stone shading is retained from the actual mesh.
from scene import satellite

xgr = np.flatnonzero(grasslike)
satg = satellite(p[xgr, :2]).mean(1)
detail = np.clip(satg - np.median(satg), -30, 30)
color[xgr] += detail[:, None] * 0.34
# Surface-normal contrast traces walls and retaining courses even away from the
# single plaza view. The source's modeled negative-winding faces are double-sided.
from heritage import transfer

plinth = np.r_[np.load(d / "plinth-mask.npy"), np.zeros(len(p) - cut, bool)]
heritage = transfer(p, n, color, cut, grasslike, grass, masonry, forest_med, plinth)
reverse = np.load(d / "reverse-wall.npz")
ids = reverse["ids"]
bw = np.asarray(reverse["weight"]).reshape(-1, 1)
color[ids] += bw * (reverse["rgb"] - color[ids])

# Ruin walls interrupt the diffuse sky and darken narrow streets. Estimate the
# sky view from the actual modeled neighborhood and preserve the measured tones.
site = p[:cut]
grid_size = 0.65
ij = np.rint((site[:, :2] - site[:, :2].min(0)) / grid_size).astype(int) + 42
hw = ij.max(0)[::-1] + 43
grid = np.full(hw, -np.inf, "f")
x, y = ij.T
np.maximum.at(grid, (y, x), site[:, 2])
grid = minimum_filter(-grid, 3) * -1
block = np.zeros(cut, "f")
for a0 in np.arange(8) * np.pi / 4:
    horizon = np.zeros(cut, "f")
    for gap in [1.6, 3.5, 6.5, 12]:
        h = grid[
            y + int(round(gap * np.sin(a0) / grid_size)),
            x + int(round(gap * np.cos(a0) / grid_size)),
        ]
        horizon = np.maximum(horizon, (h - site[:, 2] - 0.25) / gap)
    block += np.arctan(horizon) / (np.pi / 2) / 8
color[:cut] *= (1 - 0.59 * block)[:, None]
colors = np.clip(color, 0, 255)
fields = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
with (d / "model.ply").open("wb") as f:
    f.write(
        (
            "ply\nformat binary_little_endian 1.0\nelement vertex "
            + str(len(p))
            + "\n"
            + "".join("property float " + k + "\n" for k in fields)
            + "end_header\n"
        ).encode()
    )
    for ids in np.array_split(np.arange(len(p)), 15):
        norm = n[ids]
        r = np.where(abs(norm[:, 2:3]) > 0.95, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        right = np.cross(norm, r)
        right /= np.maximum(np.linalg.norm(right, axis=1)[:, None], 1e-6)
        rot = Rotation.from_matrix(
            np.stack([right, np.cross(norm, right), norm], 2)
        ).as_quat()[:, [3, 0, 1, 2]]
        sig = radius[ids]
        row = np.column_stack(
            [
                p[ids],
                (colors[ids] / 255 - 0.5) / 0.28209479,
                np.full(len(ids), 4.15),
                np.log(np.c_[sig, sig, sig * 0.23]),
                rot,
            ]
        )
        row.astype("<f4").tofile(f)
(d / "counts.json").write_text(
    json.dumps(
        dict(
            excluded_plinth=int(plinth.sum()),
            reverse_wall=len(reverse["ids"]),
            st_amant=heritage,
            total=len(p),
            site=cut,
            hill=len(p) - cut,
            terrain_photo=int(hill.sum()),
            city_photo=len(chosen),
            daylight_sandstone=masonry.tolist(),
            daylight_retaining_stone=wall.tolist(),
            daylight_lawn=grass.tolist(),
            daylight_forest=forest_med.tolist(),
            summit_camera_projection_error_px=np.linalg.norm(
                project(W, day)[0] - target, axis=1
            ).tolist(),
        ),
        indent=2,
    )
)
