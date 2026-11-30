"""Transfer observed radiance only on surfaces visible from St-Amant's overlook."""

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter
from PIL import Image
from cam import d, project
import json


def transfer(p, normals, color, cut, turf, lawn, masonry, forest, artificial):
    camera = json.loads((d / "photo-camera.json").read_text())
    raw = np.asarray(Image.open(d / "0.jpg").convert("RGB"))
    h, w = raw.shape[:2]
    uv, depth = project(p, camera)
    u, v = uv.T
    ix = np.rint(u).clip(0, 699).astype(int)
    iy = np.rint(v).clip(0, 682).astype(int)
    ok = (depth > 1) & (u > 1) & (u < 698) & (v > 1) & (v < 681)
    z = np.full((683, 700), np.inf)
    np.minimum.at(z, (iy[ok], ix[ok]), depth[ok])
    visible = ok & (depth < z[iy, ix] + np.maximum(1.2, depth * 0.012))
    land = np.arange(len(p)) >= cut
    crest = np.interp(
        np.arange(700),
        [
            0,
            40,
            76,
            100,
            124,
            150,
            166,
            193,
            206,
            224,
            253,
            277,
            306,
            329,
            346,
            365,
            395,
            422,
            469,
            516,
            555,
            595,
            638,
            674,
            699,
        ],
        [
            551,
            462,
            393,
            350,
            318,
            298,
            306,
            348,
            337,
            321,
            261,
            215,
            186,
            178,
            182,
            207,
            252,
            262,
            278,
            282,
            299,
            314,
            365,
            405,
            417,
        ],
    )
    foot = np.interp(
        np.arange(700),
        [0, 78, 130, 186, 221, 279, 330, 402, 457, 530, 601, 699],
        [551, 515, 458, 405, 391, 380, 380, 391, 408, 448, 470, 469],
    )
    top = np.full(700, np.inf)
    sel = visible & land
    np.minimum.at(top, ix[sel], v[sel])
    finite = np.isfinite(top)
    top = gaussian_filter(
        np.interp(np.arange(700), np.flatnonzero(finite), top[finite]), 2
    )
    # 4 archaeological correspondences supplement the two ridge anchors.
    world = np.array([[-48, 39, 44], [-61, 186, 36], [-18, -15, 46], [53, -72, 36]])
    measured = np.array([[220, 391], [273, 383], [270, 451], [430, 470]])
    anchor = project(world, camera)[0]
    corner = np.array([[0, 345], [699, 345], [0, 665], [699, 665]])
    offset = RBFInterpolator(
        np.vstack([anchor, corner]),
        np.vstack([measured - anchor, np.zeros((4, 2))]),
        kernel="thin_plate_spline",
        smoothing=10,
    )
    grid = np.indices((683, 700)).reshape(2, -1)[::-1].T
    offs = offset(grid).reshape(683, 700, 2)
    mu = u + offs[iy, ix, 0]
    mv = v + offs[iy, ix, 1]
    hm = v + (crest[ix] - top[ix]) * np.clip(
        (foot[ix] - v) / np.maximum(foot[ix] - top[ix], 12), 0, 1
    )

    def sample(x, y):
        x = (x * w / 700).clip(0, w - 1.01)
        y = (y * h / 683).clip(0, h - 1.01)
        i = x.astype(int)
        j = y.astype(int)
        a = (x - i)[:, None]
        b = (y - j)[:, None]
        return (1 - b) * ((1 - a) * raw[j, i] + a * raw[j, i + 1]) + b * (
            (1 - a) * raw[j + 1, i] + a * raw[j + 1, i + 1]
        )

    terrain = sel & (hm > crest[ix] + 2) & (hm < foot[ix] - 3)
    ids = np.flatnonzero(terrain)
    rgb = sample(u[ids], hm[ids])
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    rad = np.percentile(lum, [5, 50, 95])
    color[ids] = (
        forest[None, :]
        * ((lum + rad[1] * 0.25) / (rad[1] * 1.25)).clip(0.32, 2.3)[:, None]
        + np.clip(
            rgb - rgb.mean(1)[:, None] - np.median(rgb - rgb.mean(1)[:, None], axis=0),
            -14,
            14,
        )
        * 0.28
    )
    city = (
        visible
        & ~land
        & ~artificial
        & (mv > foot[np.rint(mu).clip(0, 699).astype(int)] + 1)
        & (mv < 679)
        & (mu > 2)
        & (mu < 698)
    )
    for mask, med in [(turf, lawn), (~turf, masonry)]:
        ids = np.flatnonzero(city & mask)
        rgb = sample(mu[ids], mv[ids])
        intensity = rgb @ np.array([0.2126, 0.7152, 0.0722])
        ratio = (intensity + 9) / (np.median(intensity) + 9)
        # Exposure adapts to the daytime material category, retaining the
        # source image's local stone joints, shadows and sunlit edge detail.
        base = color[ids]
        direction = camera["eye"] - p[ids]
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        inc = np.abs(np.sum(normals[ids] * direction, axis=1))
        weight = 0.73 * np.clip((inc - 0.12) / 0.36, 0, 1)
        color[ids] = (
            base
            + (med[None, :] * ratio.clip(0.32, 1.55)[:, None] - base) * weight[:, None]
        )
    return {"city": int(city.sum()), "land": int(terrain.sum())}
