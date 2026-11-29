"""Sample the Westminster survey roofs and photographically texture the facades."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from experiments.reconstruction.surface_landmarks.survey_landmarks import (
    save,
    sample_image,
)


def apply_south_garden(points, normals, colors, photo):
    """Rectify the visible south elevation onto the DSM in survey metres."""
    x, north, z = points.T
    # Victoria Tower occupies columns 110–133. Its south range continues east.
    # Only south-facing DSM risers along the outer boundary receive color.
    south_edge = 344.5 + (x - 111) * 0.084
    wall = (normals[:, 1] < -0.9) & (abs(-north - south_edge) < 4.0)
    tower = (x >= 111) & (x <= 133) & (z >= 12) & (z <= 79)
    wing = (x > 133) & (x <= 169) & (z >= 5) & (z <= 18)
    index = np.flatnonzero(wall & (tower | wing))
    # Four surveyed tower corners aligned to its south-garden photograph
    # at 750 px width. Restrict sampling to stone below the cornice.
    source = np.float32([[111, 0], [133, 0], [111, 79], [133, 79]])
    pixels = np.float32([[239, 336], [307, 335], [244, 113], [302, 111]])
    transform = cv2.getPerspectiveTransform(source, pixels)
    uv = cv2.perspectiveTransform(
        np.c_[x[index], z[index]].astype("float32")[None], transform
    )[0]
    # The foreground tree overlaps the bottom left of the tower.
    clear = ~((uv[:, 0] < 272) & (uv[:, 1] > 270))
    index = index[clear]
    colors[index] = sample_image(photo, uv[clear], 750)
    print("South-garden photograph samples:", len(index), flush=True)


def palace(root, output, south_photo=None):
    height = np.asarray(Image.open(root / "palace-complete.tif"), dtype="f")
    if height.shape != (505, 325):
        raise ValueError(
            "Requires EPSG:27700 E530100–530425, N179205–179710, one metre per pixel"
        )
    # Polygon encloses the Palace and Westminster Hall. Use the DSM itself
    # to distinguish roofs, internal courts and neighbouring streets.
    region = np.zeros(height.shape, "uint8")
    outline = np.array(
        [
            (152, 52),
            (182, 52),
            (183, 78),
            (239, 81),
            (235, 125),
            (213, 350),
            (111, 352),
            (102, 337),
            (111, 246),
            (86, 229),
            (84, 194),
            (103, 186),
            (105, 148),
            (85, 145),
            (82, 121),
            (117, 109),
            (142, 108),
            (150, 81),
        ],
        "i",
    )
    cv2.fillPoly(region, [outline], 1)
    footprint = (region != 0) & (height > 13)
    n, label, stats, _ = cv2.connectedComponentsWithStats(footprint.astype("uint8"))
    footprint = np.isin(label, np.flatnonzero(stats[:, 4] > 15)[1:])
    h = np.where(footprint, height - 5, 0)
    # Piecewise planar cells and vertical faces preserve the actual multiple
    # roof levels, buttresses, courts and the three distinct towers.
    rng = np.random.default_rng(106)
    y, x = np.where(footprint)
    total = 370000
    idx = rng.integers(0, len(x), total)
    xx = x[idx]
    yy = y[idx]
    dy, dx = np.gradient(median_filter(h, 3))
    points = [np.c_[xx + rng.random(total), -yy - rng.random(total), h[yy, xx]]]
    ns = np.c_[-dx[yy, xx], dy[yy, xx], np.ones(total)]
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    normals = [ns]
    for sx, sy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        adjacent = h[y + sy, x + sx]
        step = h[y, x] - adjacent
        sel = step > 1.0
        xs, ys, hs, base = x[sel], y[sel], step[sel], adjacent[sel]
        k = round(hs.sum() * 12)
        i = rng.choice(len(xs), k, p=hs / hs.sum(dtype="d"))
        u = rng.random(k)
        points.append(
            np.c_[
                xs[i] + (0.5 + 0.5 * sx if sx else u),
                -ys[i] - (0.5 + 0.5 * sy if sy else u),
                base[i] + hs[i] * rng.random(k),
            ]
        )
        normals.append(np.broadcast_to([sx, -sy, 0], (k, 3)))
    p = np.vstack(points)
    norm = np.vstack(normals)
    # Survey-to-photograph ties specify the central spire, both great towers,
    # the four corners of the riverside facade and the embankment.
    obj = np.array(
        [
            [170, -69, 90],
            [163, -215, 73],
            [123, -334, 97],
            [233, -86, 3],
            [205, -346, 3],
            [231, -92, 29],
            [208, -337, 28],
            [170, -69, 5],
            [123, -334, 5],
        ],
        "d",
    )
    uv = np.array(
        [
            [553, 103],
            [310, 147],
            [184, 128],
            [522, 265],
            [94, 265],
            [519, 207],
            [98, 216],
            [554, 263],
            [184, 261],
        ],
        "d",
    )

    # Long-lens river panorama. Fit a finite pinhole pose with weak center
    # constraints rather than extruding the facade photograph into the model.
    def project(xyz, v):
        eye = np.array([v[0], v[1], v[2]])
        look = np.array([165.0, -208.0, 22.0]) - eye
        look /= np.linalg.norm(look)
        right = np.cross(look, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, look)
        q = xyz - eye
        depth = q @ look
        return (
            np.column_stack((q @ right, -q @ up)) / depth[:, None] * v[3] + v[4:6],
            depth,
        )

    def residual(v):
        return (project(obj, v)[0] - uv).ravel()

    v = least_squares(
        residual,
        [640, -165, 8, 770, 310, 217],
        bounds=([350, -550, 2, 250, 180, 120], [1600, 140, 45, 4700, 470, 310]),
        loss="soft_l1",
        f_scale=4,
    ).x
    pix, depth = project(p, v)
    # Roof colors have no measured orthophoto. Start with slate and limestone
    # inferred from the source photos, then overwrite camera-visible details.
    roof = norm[:, 2] > 0.25
    block = np.floor(p[:, 0] * 0.6) + np.floor(p[:, 1] * 0.4) + np.floor(p[:, 2])
    grain = 0.99 + 0.035 * np.sin(block * 2.14)
    col = np.tile([0.70, 0.64, 0.54], (len(p), 1)) * grain[:, None]
    col[roof] = [0.34, 0.35, 0.36]
    # In shadowed courts use repeated windows from a real unobstructed palace
    # bay. This texture is inferred; the courtyard footprints come from LiDAR.
    wall = ~roof
    along = p[:, 0] * abs(norm[:, 1]) + p[:, 1] * abs(norm[:, 0])
    tile = np.c_[255 + (along % 7.5) / 7.5 * 12, 254 - (p[:, 2] % 22) / 22 * 25]
    col[wall] = sample_image(root / "palace-day-ref.jpg", tile[wall], 820) * 0.95
    px = np.round(pix).astype(int)
    valid = (
        (px[:, 0] >= 90)
        & (px[:, 0] <= 567)
        & (px[:, 1] > 95)
        & (px[:, 1] < 268)
        & (depth > 0)
    )
    ii = np.flatnonzero(valid)
    w, hp = 820, 370
    db = np.full((hp, w), np.inf, "f")
    np.minimum.at(db, (px[ii, 1], px[ii, 0]), depth[ii])
    db = cv2.erode(db, np.ones((3, 3), "uint8"))
    ii = ii[depth[ii] < db[px[ii, 1], px[ii, 0]] + 10]
    photo = sample_image(root / "palace-day-ref.jpg", pix[ii], 820)
    sky = (photo[:, 2] > photo[:, 0] * 1.035) & (photo[:, 2] > photo[:, 1])
    take = ~sky
    col[ii[take]] = photo[take]
    if south_photo is not None:
        apply_south_garden(p, norm, col, south_photo)
    # Front-facing camera along the river. Normalize all axes together.
    p -= np.array([165, -202, 0])
    p /= 300
    save(output, p, norm, col, np.full(len(p), 0.40 / 300), 0.42)
    print(
        "Elevation tie errors at 820px",
        np.linalg.norm(project(obj, v)[0] - uv, axis=1).round(2).tolist(),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--south-photo", type=Path)
    palace(**vars(a.parse_args()))
