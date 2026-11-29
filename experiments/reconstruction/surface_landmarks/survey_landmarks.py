"""Generate splats from Sather/Golden Gate laser returns or the Westminster DSM."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from experiments.reconstruction.clock_surface_splats import bilinear
from experiments.reconstruction.westmount_surface.fill_gaps import FIELDS
from plyfile import PlyData, PlyElement


def save(path, pos, normal, color, sigma, thin=0.28):
    n = len(pos)
    q = np.column_stack((1 + normal[:, 2], -normal[:, 1], normal[:, 0], np.zeros(n)))
    size = np.linalg.norm(q, axis=1)
    q[size < 1e-6] = [0, 1, 0, 0]
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    sigma = np.broadcast_to(sigma, (n,))
    data = np.column_stack(
        (
            pos,
            (np.clip(color, 0, 1) - 0.5) / 0.28209479,
            np.full(n, 3.6),
            np.log(sigma),
            np.log(sigma),
            np.log(sigma * thin),
            q,
        )
    ).astype("<f4")
    PlyData(
        [PlyElement.describe(data.view([(k, "<f4") for k in FIELDS]).ravel(), "vertex")]
    ).write(path)
    print(path.name, n, "bounds", pos.min(0), pos.max(0), flush=True)


def sample_image(photo, xy, width):
    a = np.asarray(Image.open(photo).convert("RGB"))
    scale = a.shape[1] / width
    return (
        bilinear(
            a,
            np.clip(xy[:, 0] * scale, 0, a.shape[1] - 1.001),
            np.clip(xy[:, 1] * scale, 0, a.shape[0] - 1.001),
        )
        / 255.0
    )


def sather_face_color(photo_root, camera, u, altitude):
    # Interpolate scanline endpoints measured on this photograph. Inset half a
    # texel near the silhouette so background does not tint the masonry.
    bounds = np.asarray(camera["edge_pixels"])
    levels = camera["levels"]
    left, right = [
        np.column_stack([np.interp(altitude, levels, edge[:, k]) for k in range(2)])
        for edge in (bounds[:, 0], bounds[:, 1])
    ]
    v = (0.025 + 0.95 * u)[:, None]
    photo = photo_root / "images" / camera["photo"]["name"]
    color = sample_image(photo, left * (1 - v) + right * v, camera["reference_width"])
    # Trees hide the foot in two photos. Use a neutral sample from the same
    # facade below the last surveyed image edge, rather than extending tree pixels.
    hidden = altitude < levels[0]
    if np.any(hidden):
        edge_band = (altitude >= levels[0] + 2) & (altitude < levels[0] + 5)
        color[hidden] = np.median(color[edge_band], axis=0)
    return color


def sather(root, path, photo_root=None):
    cloud = np.load(root / "CA_AlamedaCo_3_2021.npy")
    a = np.deg2rad(16)
    axis = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = (cloud[:, :2] - [-2.16, -0.18]) @ axis
    z = cloud[:, 2]
    # Median cross sections from the four surveyed faces, preserving the
    # shoulder, bell chamber and pyramid. Trees are outside the shaft crop.
    height = np.arange(98.5, 190.95, 0.15)
    widths = []
    for level in height:
        band = xy[(abs(z - level) < 0.35) & (abs(xy).max(axis=1) < 6.4)]
        if len(band) < 12:
            widths.append(np.nan)
            continue
        widths.append(np.quantile(abs(band).max(axis=1), 0.66))
    widths = np.array(widths)
    known = np.isfinite(widths)
    widths = np.interp(height, height[known], widths[known])
    widths = median_filter(widths, 5)
    # The upper finial is narrower than a typical laser footprint.
    widths[height > 186] = np.interp(
        height[height > 186], [186, 190.95], [widths[height <= 186][-1], 0.06]
    )
    u = np.tile((np.arange(185) + 0.5) / 185, len(height))
    h = np.repeat(height, 185)
    half = np.repeat(widths, 185)
    positions = []
    normals = []
    colors = []
    # Perspective-rectified detail from opposite camera directions. The lower
    # shaft, which is obscured by trees in the close views, uses the axial photo.
    cameras = (
        json.loads(Path(__file__).with_name("sather-exterior-views.json").read_text())
        if photo_root
        else None
    )
    for face in range(4):
        angle = face * np.pi / 2
        n = np.array([np.cos(angle), np.sin(angle), 0])
        t = np.array([-n[1], n[0], 0])
        pos = half[:, None] * n + (u * 2 - 1)[:, None] * half[:, None] * t
        pos[:, 2] = h - 98.5
        if photo_root:
            col = sather_face_color(photo_root, cameras[face], u, h)
        else:
            # Coordinates on the axial reference, measured at the shaft, bell and roof bands.
            ys = np.interp(
                h,
                [98.5, 147, 159, 166, 171.5, 187, 190.95],
                [468, 240, 175, 140, 99, 40, 24],
            )
            center = np.interp(h, [98.5, 171, 191], [294, 292, 293])
            rad = np.interp(h, [98.5, 159, 171, 187, 191], [28, 25, 23, 5, 0.5])
            col = sample_image(
                root / "campanile-ref.jpg",
                np.c_[center + (u * 2 - 1) * rad * 0.94, ys],
                507,
            )
            # Correct the blue cast of the historical scan using the white shaft.
            col = np.clip(col * [1.12, 1.01, 0.88], 0, 1)
            # Larger modern photographs resolve the clock hands and bell arches.
            if face in (0, 1):
                src = root / "sather-ref.jpg"
                w = 438
                left = (
                    np.array([[159, 253], [209, 226], [214, 104], [169, 133]], "f")
                    if face == 0
                    else np.array([[209, 226], [260, 251], [257, 133], [214, 104]], "f")
                )
            else:
                src = root / "sather-side-ref.jpg"
                w = 820
                left = (
                    np.array([[383, 222], [407, 231], [407, 147], [383, 159]], "f")
                    if face == 2
                    else np.array([[407, 231], [433, 218], [433, 158], [407, 147]], "f")
                )
            lo = 149 if face in (2, 3) else 146
            H = cv2.getPerspectiveTransform(
                np.float32([[0, lo], [1, lo], [1, 171.5], [0, 171.5]]), left
            )
            pix = cv2.perspectiveTransform(np.c_[u, h].astype("f")[None], H)[0]
            detail = sample_image(src, pix, w)
            source_region = (h >= lo) & (h <= 171.5)
            col[source_region] = detail[source_region]
        # Use the survey to distinguish the open belfry from its darker mullions.
        open_bell = (h > 162.8) & (h < 168.3) & (col.mean(1) < 0.23)
        keep = ~open_bell
        col = 0.89 * col + 0.11 * np.mean(col, axis=1, keepdims=True)
        normal = np.tile(n, (len(pos), 1))
        positions.append(pos[keep])
        normals.append(normal[keep])
        colors.append(col[keep])
    p = np.concatenate(positions) / 92.45
    save(path, p, np.concatenate(normals), np.concatenate(colors), 0.00122)


def bridge(root, path):
    data = np.load(root / "CA_SanFrancisco_1_B23.npy", mmap_mode="r")
    # Survey coordinates in metres. The north pier has the strongest return
    # coverage. Its opposite faces support the symmetry completion on the south pier.
    east, north, z = data[:, :3].T
    long = (north - 0.105 * east) / np.sqrt(1 + 0.105**2)
    across = (east + 0.105 * north + 16.1) / np.sqrt(1 + 0.105**2)
    # Center the tower/cable planes on the better sampled northern approach.
    across -= 0.013 * long - 8.0
    stations = np.arange(0, 1005, 5)
    heights = []
    for station in stations:
        strip = (abs(long - station) < 3) & (abs(across) < 9) & (z > 55) & (z < 89)
        heights.append(np.median(z[strip]) if np.any(strip) else np.nan)
    valid = np.isfinite(heights)
    profile = median_filter(
        np.interp(stations, stations[valid], np.asarray(heights)[valid]), 7
    )

    def deck_height(x):
        return np.interp(abs(x), stations, profile)

    main = np.abs(long) < 1000
    deck = deck_height(long)
    pier = (np.abs(np.abs(long) - 631) < 20) & (np.abs(across) < 19)
    structural = (
        main
        & (np.abs(across) < 17.5)
        & (z < 235)
        & ((z > deck - 15) | (pier & (z > 1)))
        & (data[:, 4] != 7)
        & (data[:, 4] != 18)
    )
    points = np.column_stack((long[structural], across[structural], z[structural]))
    intensity = data[structural, 3]
    # Equalize spatial support before deriving normals. Duplicated flight lines
    # otherwise make the dense northern deck saturate relative to the south.
    cell = np.floor(points / [0.73, 0.45, 0.55]).astype("i")
    _, ids = np.unique(cell, axis=0, return_index=True)
    p = points[ids]
    i = intensity[ids]
    north_side = p[:, 0] > 0
    opposite = p[north_side].copy()
    opposite[:, 0] *= -1
    missing = cKDTree(p).query(opposite, k=1, workers=2)[0] > 1.35
    p = np.vstack([p, opposite[missing]])
    i = np.r_[i, i[north_side][missing]]
    # Estimate the local tangent from neighbouring measured returns.
    tree = cKDTree(p)
    normals = []
    for part in np.array_split(p, max(1, len(p) // 12000)):
        _, idx = tree.query(part, k=12, workers=2)
        delta = p[idx] - p[idx].mean(1, keepdims=True)
        normals.append(
            np.linalg.eigh(np.einsum("nki,nkj->nij", delta, delta))[1][:, :, 0]
        )
    n = np.concatenate(normals)
    deck = deck_height(p[:, 0])
    road = (abs(p[:, 1]) < 13.5) & (abs(p[:, 2] - deck) < 2.8) & (abs(n[:, 2]) > 0.65)
    concrete = (p[:, 2] < 29) & (abs(abs(p[:, 0]) - 631) < 25)
    color = np.tile([0.84, 0.32, 0.18], (len(p), 1))
    color[road] = [0.275, 0.28, 0.29]
    color[concrete] = [0.54, 0.53, 0.48]
    fac = (0.90 + 0.13 * np.clip(i / 48000, 0, 1)) * (0.9 + 0.1 * abs(n[:, 2]))
    color *= fac[:, None]
    # Follow the observed north cable elevations through both spans. A straight
    # interpolation to the end anchor left suspenders sticking above the cable.
    nodes = np.unique(np.r_[np.arange(0, 994, 15.24), 630.5, 989])
    heights = []
    for station in nodes:
        strip = (
            (abs(long - station) < 5)
            & (abs(across) > 7)
            & (abs(across) < 18)
            & (z < 230)
        )
        sample = z[strip]
        heights.append(np.quantile(sample, 0.992) if len(sample) > 30 else np.nan)
    heights = np.asarray(heights)
    good = np.isfinite(heights)
    heights = np.interp(nodes, nodes[good], heights[good])

    def cable_height(x):
        return np.interp(np.abs(x), nodes, heights)

    # Remove stray aerial returns above the measured silhouette and underneath
    # the road away from piers. Leave headroom for real street furniture.
    keep = (p[:, 2] <= np.maximum(cable_height(p[:, 0]) + 2.5, deck + 5)) & (
        (p[:, 2] >= deck - 10) | (abs(abs(p[:, 0]) - 631) < 21)
    )
    p, n, color = p[keep], n[keep], color[keep]
    radii = [np.full(len(p), 0.92)]
    positions = [p]
    directions = [n]
    colors = [color]

    def add(x, y, h, rgb, normal, radius):
        x, y, h = np.broadcast_arrays(x, y, h)
        points = np.column_stack((x.ravel(), y.ravel(), h.ravel()))
        positions.append(points)
        directions.append(np.broadcast_to(normal, points.shape))
        colors.append(np.broadcast_to(rgb, points.shape))
        radii.append(np.full(len(points), radius))

    # The full-span 17.5 m crop clips the outer walls of the north footing
    # and steel shafts. Recover dense local returns inside their surveyed
    # bounds. Reserve one fifth of the raw rows for the coverage comparison.
    footing = (
        (long > 614.0) & (long < 635.6) & (abs(across) < 21.4) & (z > 3) & (z < 29)
    )
    shaft = (
        (long > 617.0)
        & (long < 633.2)
        & (abs(across) > 9)
        & (abs(across) < 18.5)
        & (z >= 29)
        & (z < 226)
    )
    eligible = np.flatnonzero(
        (footing | shaft) & (data[:, 4] != 7) & (data[:, 4] != 18)
    )
    observed = eligible[eligible % 5 != 0]
    raw = np.column_stack((long[observed], across[observed], z[observed]))
    voxels = np.floor(raw / 0.32).astype(np.int32)
    _, first = np.unique(voxels, axis=0, return_index=True)
    sampled = raw[first]
    d, neighbors = cKDTree(raw).query(sampled, k=12, workers=2)
    # Twelve returns within 0.9 m constrain the tangent to measured material.
    stable = d[:, -1] < 0.9
    sampled = sampled[stable]
    neighbors = neighbors[stable]
    local = raw[neighbors]
    delta = local - local.mean(axis=1, keepdims=True)
    surface_normal = np.linalg.eigh(np.einsum("nki,nkj->nij", delta, delta))[1][:, :, 0]
    for sign in (1, -1):
        # The two foundations differ. Only the steel section participates in
        # the existing opposite-tower symmetry completion.
        target = sampled.copy()
        target[:, 0] *= sign
        nearest = tree.query(target, workers=2)[0]
        keep_local = (nearest > 0.40) & ((sign == 1) | (sampled[:, 2] >= 29))
        xyz = target[keep_local]
        normal = surface_normal[keep_local].copy()
        normal[:, 0] *= sign
        material = np.tile([0.71, 0.255, 0.145], (len(xyz), 1))
        material[xyz[:, 2] < 29] = [0.50, 0.49, 0.45]
        positions.append(xyz)
        directions.append(normal)
        colors.append(material)
        radii.append(np.full(len(xyz), 0.40))

    # Under the road the east shaft loses all returns through a continuous
    # height band. Trace only vertical faces independently observed at both
    # ends of that shaft. Never span the opening between the two legs.
    low = raw[(raw[:, 2] > 21.5) & (raw[:, 2] < 30)]
    high = raw[(raw[:, 2] > 80) & (raw[:, 2] < 96)]
    section = (
        (sampled[:, 2] > 91)
        & (sampled[:, 2] < 108)
        & (np.abs(surface_normal[:, 2]) < 0.20)
    )
    outline, tangent = sampled[section], surface_normal[section]
    _, indices = np.unique(np.floor(outline[:, :2] / 0.35), axis=0, return_index=True)
    outline, tangent = outline[indices], tangent[indices]
    dl, il = cKDTree(low[:, :2]).query(outline[:, :2])
    dh, ih = cKDTree(high[:, :2]).query(outline[:, :2])
    paired = (dl < 0.42) & (dh < 0.42)
    bottom, top = low[il[paired]], high[ih[paired]]
    tangent = tangent[paired]
    levels = np.arange(27.0, 79.0, 0.38)
    t = np.clip(
        (levels[None, :] - bottom[:, 2:3]) / (top[:, 2:3] - bottom[:, 2:3]), 0, 1
    )
    xy = bottom[:, None, :2] + t[:, :, None] * (top - bottom)[:, None, :2]
    uprights = np.dstack((xy, np.broadcast_to(levels, t.shape))).reshape(-1, 3)
    faces = np.repeat(tangent, len(levels), axis=0)
    existing = cKDTree(np.concatenate(positions))
    for sign in (1, -1):
        target = uprights.copy()
        target[:, 0] *= sign
        # Mirrored samples stop above the concrete on the opposite tower.
        needed = (existing.query(target, workers=2)[0] > 0.45) & (target[:, 2] >= 29)
        xyz = target[needed]
        normal = faces[needed].copy()
        normal[:, 0] *= sign
        positions.append(xyz)
        directions.append(normal)
        colors.append(np.broadcast_to([0.71, 0.255, 0.145], xyz.shape))
        radii.append(np.full(len(xyz), 0.39))

    # Deck depth and crown follow the survey. Underlay the observed road with a
    # continuous tangent surface, using the district's 27 m total deck width.
    x, y = np.meshgrid(np.arange(-988, 988.1, 0.60), np.arange(-13.5, 13.51, 0.42))
    pavement = deck_height(x) + 0.05 - 0.13 * (abs(y) / 13.5) ** 2
    road = np.broadcast_to([0.31, 0.315, 0.32], (x.size, 3)).copy()
    road[abs(y.ravel()) > 9.5] = [0.59, 0.57, 0.54]
    add(x, y, pavement, road, [0, 0, 1], 0.52)
    # Keep asphalt samples above the underlay; suppress orange survey specks on
    # the travelled surface (vehicles and shadows have inconsistent return normals).
    is_road = (abs(p[:, 1]) < 9.45) & (abs(p[:, 2] - deck_height(p[:, 0])) < 1.15)
    colors[0][is_road] = [0.31, 0.315, 0.32]
    orange = [0.72, 0.255, 0.145]
    u = np.arange(-988, 988.01, 0.46)
    for side in (-1, 1):
        across_side = side * 13.25
        add(u, across_side, cable_height(u), orange, [0, side, 0], 0.79)
        for offset, radius in [(1.18, 0.40), (-0.6, 0.58), (-7.1, 0.52)]:
            add(u, across_side, deck_height(u) + offset, orange, [0, side, 0], radius)
        for station in np.arange(-64, 65) * 15.24:
            h0 = deck_height(station)
            line = np.arange(h0 + 0.45, cable_height(station), 0.4)
            add(station, across_side, line, orange, [0, side, 0], 0.52)
            # Triangular observed truss pattern; retain open bays between members.
            t = np.linspace(0, 1, 28)
            for offset, dz in [(0, -6.5), (7.62, 6.5)]:
                xs = station + offset + 7.62 * t
                h = deck_height(xs) + (-0.6 if dz < 0 else -7.1) + dz * t
                add(xs, across_side, h, orange, [0, side, 0], 0.48)
    p = np.concatenate(positions)
    n = np.concatenate(directions).copy()
    color = np.concatenate(colors)
    sigma = np.concatenate(radii) / 2000
    # North, west, up is a right-handed frame for georeferenced photo projection.
    p[:, 1] *= -1
    n[:, 1] *= -1
    save(path, p / 2000, n, color, sigma, 0.65)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=["sather", "bridge"])
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--photo-root", type=Path)
    args = ap.parse_args()
    if args.scene == "sather":
        sather(args.root, args.output, args.photo_root)
    else:
        bridge(args.root, args.output)
