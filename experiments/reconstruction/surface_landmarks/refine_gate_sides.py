"""Refine the roofs and side porticos of the Berlin Brandenburg Gate splat."""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def read_cloud(path: Path) -> tuple[bytes, np.ndarray]:
    """Read the 14-channel little-endian Gaussian PLY used by these exports."""
    with path.open("rb") as stream:
        header = bytearray()
        for line in stream:
            header.extend(line)
            if line == b"end_header\n":
                break
        else:
            raise ValueError(f"No PLY header in {path}")
        if b"format binary_little_endian" not in header:
            raise ValueError(f"Expected binary little-endian PLY in {path}")
        return bytes(header), np.fromfile(stream, "<f4").reshape(-1, 14)


def reconstruct(baseline: Path, survey: Path, detail_photo: Path, output: Path) -> None:
    hdr, base = read_cloud(baseline)
    _, aerial = read_cloud(survey)
    # Transform the normalized Berlin survey into the terrestrial model frame.
    rot = Rotation.from_euler("z", 91.41527979, degrees=True)
    aerial[:, :3] = rot.apply(aerial[:, :3] * 67.646204) + [
        -3.10682227,
        -25.5603248,
        -0.37944729,
    ]
    aerial[:, 7:10] += np.log(67.646204)
    aerial[:, 10:14] = (
        rot * Rotation.from_quat(aerial[:, [11, 12, 13, 10]])
    ).as_quat()[:, [3, 0, 1, 2]]
    with Image.open(detail_photo) as image:
        photo = np.array(
            image.convert("RGB").resize((959, 720), Image.Resampling.LANCZOS)
        )

    def mask_roof(cloud):
        x, y, z = cloud[:, :3].T
        protected = (abs(x + 4.75) < 6.15) & (abs(y + 23.75) < 7.0)
        return (
            (x > -21.9)
            & (x < 13.1)
            & (y > -31.7)
            & (y < -16.1)
            & (z > 17.25)
            & (z < 21.1)
            & ~protected
        )

    old_roof = mask_roof(base)
    new_roof = mask_roof(aerial)
    remaining = base[~old_roof].copy()
    sur = aerial[new_roof].copy()
    pieces = []
    counts = {}

    def tex(uv, quad):
        H = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(quad)
        )
        h = uv @ H[:, :2].T + H[:, 2]
        xy = h[:, :2] / h[:, 2:]
        x, y = np.rint(xy).astype(int).T
        return photo[y, x] / 255.0

    def anchor(cloud, world, quad, name):
        w = np.array(world)
        ab = np.stack([w[1] - w[0], w[3] - w[0]], axis=1)
        f = (cloud[:, :3] - w[0]) @ np.linalg.pinv(ab).T
        dist = np.linalg.norm(cloud[:, :3] - (f @ ab.T + w[0]), axis=1)
        use = (dist < 0.65) & (f.min(1) >= 0) & (f.max(1) <= 1)
        color = tex(f[use], quad)
        cloud[use, 3:6] = 0.12 * cloud[use, 3:6] + 0.88 * (color - 0.5) / 0.28209479
        counts[name] = int(use.sum())

    def emit(p, color, n, a, step):
        a = np.array(a, float)
        a /= np.linalg.norm(a)
        n = np.array(n, float)
        n /= np.linalg.norm(n)
        b = np.cross(n, a)
        b /= np.linalg.norm(b)
        block = np.empty((len(p), 14), dtype="<f4")
        block[:, :3] = p
        block[:, 3:6] = (color - 0.5) / 0.28209479
        block[:, 6] = 4.5
        block[:, 7:10] = np.log([step * 0.75, step * 0.75, 0.014])
        block[:, 10:14] = Rotation.from_matrix(np.stack([a, b, n], 1)).as_quat()[
            [3, 0, 1, 2]
        ]
        pieces.append(block)

    def patch(world, quad=None, tri=False, roof=None):
        w = np.array(world)
        a = w[1] - w[0]
        b = w[3] - w[0]
        step = 0.058
        nu, nv = (
            np.ceil([np.linalg.norm(a) / step, np.linalg.norm(b) / step]).astype(int)
            + 1
        )
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
        f = np.c_[u.ravel(), v.ravel()]
        if tri:
            f = f[f.sum(1) <= 1]
        p = w[0] + f[:, 0:1] * a + f[:, 1:2] * b
        if roof is not None:
            tree, samples = roof
            _, ix = tree.query(p, k=3)
            color = 0.5 + 0.28209479 * np.median(samples[ix, 3:6], axis=1)
        else:
            color = tex(f, quad)
        emit(p, color, np.cross(a, b), a, step)

    def portico(north: bool):
        # Survey ridge, eave and terminal coordinates are independently set for each pavilion.
        # The photograph supplies a counterpart material patch for the north colonnade.
        xf, xb, west, east = (
            (-36.35, -21.1, -29.85, -18.45) if north else (27.65, 12.3, -29.10, -17.8)
        )
        mid = (west + east) * 0.5
        eave, peak, lintel = 9.05, 10.62, 7.85
        x, y, z = aerial[:, :3].T
        samples = aerial[
            (x > min(xf, xb) - 0.5)
            & (x < max(xf, xb) + 0.5)
            & (y > west - 0.7)
            & (y < east + 0.7)
            & (z > 8.55)
            & (z < 11.3)
        ]
        # Reject adjoining walls and trees near the survey crop boundary.
        roof_rgb = 0.5 + 0.28209479 * samples[:, 3:6]
        keep = (
            (roof_rgb.mean(1) > 0.46)
            & (roof_rgb[:, 1] > roof_rgb[:, 0] * 0.96)
            & (roof_rgb[:, 1] > roof_rgb[:, 2] * 0.94)
        )
        samples = samples[keep]
        roof = (cKDTree(samples[:, :3]), samples)
        # Pavement beneath the colonnades, restricted to the measured portico footprints.
        # Tile an unobstructed patch of photographed paving at pedestrian scale.
        xa, xbounds = sorted((xf + np.sign(xf - xb) * 0.52, xb))
        xx = np.linspace(xa, xbounds, 8)
        yy = np.linspace(west - 0.33, east + 0.33, 6)
        for x0, x1 in zip(xx, xx[1:]):
            for y0, y1 in zip(yy, yy[1:]):
                patch(
                    [
                        [x0, y0, -0.10],
                        [x1, y0, -0.10],
                        [x1, y1, -0.10],
                        [x0, y1, -0.10],
                    ],
                    [[680, 683], [717, 683], [717, 712], [680, 712]],
                )
        for edge in (west, east):
            patch(
                [[xf, mid, peak], [xf, edge, eave], [xb, edge, eave], [xb, mid, peak]],
                roof=roof,
            )
        patch(
            [
                [xf, west, eave],
                [xf, east, eave],
                [xf, east + (mid - west), peak],
                [xf, mid, peak],
            ],
            [[560, 474], [751, 472], [850, 439], [661, 440]],
            True,
        )
        patch(
            [
                [xf, west, eave],
                [xf, east, eave],
                [xf, east, lintel],
                [xf, west, lintel],
            ],
            [[560, 478], [754, 473], [752, 502], [562, 504]],
        )
        for edge in (west, east):
            patch(
                [
                    [xf, edge, eave],
                    [xb, edge, eave],
                    [xb, edge, lintel],
                    [xf, edge, lintel],
                ],
                [[558, 479], [465, 448], [466, 469], [559, 505]],
            )
        # Four columns at each terminal facade and six along each side including the corner.
        for i, xc in enumerate(
            np.linspace(xf + np.sign(xb - xf) * 0.65, xb - np.sign(xb - xf) * 0.45, 6)
        ):
            yy = (
                np.linspace(west + 0.65, east - 0.65, 4)
                if i == 0
                else [west + 0.65, east - 0.65]
            )
            for yc in yy:
                theta = np.linspace(0, 2 * np.pi, 61, endpoint=False)
                t, h = np.meshgrid(theta, np.linspace(0, lintel, 141))
                radius = (
                    0.405
                    + 0.08 * (1 - h / lintel)
                    + 0.012 * np.cos(t * 20)
                    + 0.13 * (h < 0.3)
                    + 0.09 * (h > 0.93 * lintel)
                )
                p = np.stack(
                    [xc + radius * np.cos(t), yc + radius * np.sin(t), h], axis=-1
                )
                # Central shaft sampled above pedestrians, including photographic vertical fluting.
                sy = np.rint(633 - h / lintel * 121).astype(int)
                sx = np.rint(628 + 7 * np.cos(t + 0.25)).astype(int)
                colors = (photo[sy, sx] / 255.0) * (0.93 + 0.07 * np.cos(t))[:, :, None]
                for j, ang in enumerate(theta):
                    emit(
                        p[:, j],
                        colors[:, j],
                        [np.cos(ang), np.sin(ang), 0],
                        [0, 0, 1],
                        0.052,
                    )
        # Local correspondence for stonework. North uses the photographed counterpart.
        if north:
            top, wall, cornice = -20.72, -20.65, -21.25
        else:
            top, wall, cornice = 11.25, 11.4, 12.0

        def endplane(x, yy, z1, z2):
            left, right = yy
            return [[x, left, z1], [x, right, z1], [x, right, z2], [x, left, z2]]

        suffix = "_north" if north else "_south"
        anchor(
            sur,
            endplane(top, [-28.3, -19.9], 20.08, 17.28),
            [[488, 228], [628, 224], [627, 279], [489, 285]],
            "upper" + suffix,
        )
        anchor(
            remaining,
            endplane(wall, [-29.6, -19.0], 14, 10),
            [[495, 348], [628, 344], [626, 417], [494, 417]],
            "panel" + suffix,
        )
        anchor(
            remaining,
            endplane(cornice, [-30.45, -18.15], 16.9, 14),
            [[443, 295], [686, 287], [661, 340], [467, 348]],
            "frieze" + suffix,
        )

    for north in (False, True):
        portico(north)
    result = np.concatenate([remaining, sur, *pieces])
    added = sum(map(len, pieces))
    with output.open("wb") as f:
        f.write(
            re.sub(
                rb"element vertex \d+", f"element vertex {len(result)}".encode(), hdr
            )
        )
        result.tofile(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("baseline", "survey", "detail_photo", "output"):
        parser.add_argument(param, type=Path)
    reconstruct(**vars(parser.parse_args()))
