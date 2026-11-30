"""Sample Petrie's measured courses and project full-resolution Google photography."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from build import GIZA, pano_sample, project
from geom import rotate

# Additional summit and base-corner registrations in 800 x 600 reference views.
# The western station at the base has a very low angle to the upper courses.
# Use the southwest view there and reserve the close camera for the lower stone.
SOURCES = [
    [
        (0, *GIZA[0][1:]),
        (6, [[198, 337], [696, 342], [395, 198]], []),
        (1, [[84, 319], [597, 343], [414, 203]], []),
    ],
    [(2, *GIZA[1][1:]), (7, [[411, 319], [460, 317], [398, 262]], [])],
    [
        (8, *GIZA[2][1:]),
        (
            10,
            [[393, 325], [502, 307], [391, 225]],
            [[[462, 307], [496, 296], [510, 295], [507, 320], [463, 325]]],
        ),
        (
            7,
            [[327, 320], [411, 319], [398, 262]],
            [[[348, 313], [393, 309], [398, 325], [346, 326]]],
        ),
    ],
    [
        (
            12,
            [[98, 343], [505, 349], [363, 140]],
            [
                [
                    [75, 328],
                    [213, 329],
                    [380, 337],
                    [437, 333],
                    [515, 341],
                    [560, 355],
                    [76, 355],
                ]
            ],
        ),
        (10, [[295, 326], [393, 325], [391, 225]], []),
        (4, *GIZA[3][1:]),
    ],
]
FIELDS = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()


def face_points(levels, face):
    sections = []
    spacing = 0.178
    for low, high in zip(levels[:-1], levels[1:]):
        outer, inner = 115.17 * (1 - np.array([low, high]) / 146.5)
        for tread in (False, True):
            height = outer - inner if tread else high - low
            nv = max(1, round(height / spacing))
            nx = round(2 * outer / spacing)
            # Cell-centered grid: no doubled row at the transition to the next course.
            v, u = np.meshgrid(
                (np.arange(nv) + 0.5) / nv, (np.arange(nx) + 0.5) / nx, indexing="ij"
            )
            r = outer + (inner - outer) * v if tread else np.full_like(v, outer)
            z = np.full_like(v, high) if tread else low + (high - low) * v
            pos = rotate(
                np.c_[((2 * u - 1) * r).ravel(), r.ravel(), z.ravel()], 90 * face
            )
            n = rotate([0, 0, 1] if tread else [0, 1, 0], 90 * face)
            ax = rotate([1, 0, 0], 90 * face)
            quat = Rotation.from_matrix(
                np.stack([ax, np.cross(n, ax), n], 1)
            ).as_quat()[[3, 0, 1, 2]]
            row = np.empty((len(pos), 14), "f")
            row[:, :3] = pos
            row[:, 6] = 4.4
            row[:, 7:10] = np.log([0.65 * 2 * outer / nx, 0.65 * height / nv, 0.044])
            row[:, 10:] = quat
            sections.append(row)
    return np.concatenate(sections)


def samples(cam, anchors, observed, masks, points, cache):
    # The southwest panorama sees three base corners and both faces. Resection
    # across them preserves its projective geometry throughout both elevations.
    if cam["i"] == 10:
        fit_points = np.array(
            [
                [-115.17, 115.17, 0],
                [-115.17, -115.17, 0],
                [115.17, -115.17, 0],
                [-5, -5, 138.48],
            ]
        )
        fit_pixels = np.array([[294, 325], [393, 325], [501, 307], [391, 225]])

        def coordinates(world, t):
            view = (
                (world - np.asarray(cam["camera"]) - t[3:])
                @ np.array(cam["rotation"]).T
                @ Rotation.from_rotvec(t[:3]).as_matrix()
            )
            return np.c_[
                400 + cam["focal"] * view[:, 0] / view[:, 2],
                300 - cam["focal"] * view[:, 1] / view[:, 2],
            ]

        def residual(t):
            return np.r_[
                (coordinates(fit_points, t) - fit_pixels).ravel(),
                t[:3] * 2,
                t[3:] * 0.04,
            ]

        fit = least_squares(residual, np.zeros(6), loss="soft_l1", f_scale=1.5)
        physical = coordinates(points, fit.x)
    else:
        physical = None
    uvref = np.asarray(observed, "f")
    work = project(cam, anchors).astype("f")
    matrix = cv2.getAffineTransform(work, uvref)
    uv = project(cam, points) @ matrix[:, :2].T + matrix[:, 2]
    # An inward half-pixel on the photographed outline avoids sky interpolation.
    uv = uvref.mean(0) + (uv - uvref.mean(0)) * 0.995
    if physical is not None:
        uv = physical
    rgb = pano_sample(cam, uv, cache)
    # Modest source-image unsharp masking recovers contrast attenuated by
    # bilinear panorama sampling and subsequent Gaussian reconstruction.
    # The kernel subtends approximately 1.2 original panorama pixels.
    step = cam["focal"] * 2 * np.pi / cam["source"]["imageWidth"] * 1.2
    low = (
        sum(
            pano_sample(cam, uv + delta, cache)
            for delta in [[step, 0], [-step, 0], [0, step], [0, -step]]
        )
        * 0.25
    )
    rgb = np.clip(rgb + 0.48 * (rgb - low), 0, 255)
    valid = (
        (rgb[:, 0] - rgb[:, 2] > 5) & (rgb[:, 0] > rgb[:, 1] - 1) & (rgb.mean(1) > 41)
    )
    for poly in masks:
        raster = np.zeros((600, 800), np.uint8)
        cv2.fillPoly(raster, [np.int32(poly)], 1)
        x, y = np.rint(uv).astype(int).T
        valid &= raster[y.clip(0, 599), x.clip(0, 799)] == 0
    return rgb, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cameras", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    cams = json.loads(args.cameras.read_text())
    manifest = {}
    for folder in ["full", "extra", "west"]:
        for rec in json.loads((out / folder / "manifest.json").read_text())[
            "panoramas"
        ]:
            i = int(rec["stations"][0])
            assert (
                rec["tile_zoom"] == 5
                and rec["camera"]["copyright"] == "From the Owner, Photo by: Google"
            )
            cams[i]["pano"] = rec["name"]
            cams[i]["folder"] = str(out / folder)
            manifest[i] = rec
    levels = np.r_[
        0,
        np.array(
            json.loads(Path(__file__).with_name("giza-course-levels.json").read_text())[
                "top_elevations_inches"
            ]
        )
        * 0.0254,
    ]
    faces = []
    evidence = []
    for face, sources in enumerate(SOURCES):
        row = face_points(levels, face)
        world = row[:, :3]
        x, y, z = rotate(world, -90 * face).T
        # Planimetric camera registration uses the corner and center of the
        # truncated summit. Apply the same continuous face map across each ledge.
        frac = x / y
        radius = 115.17 * (1 - z / 146.5)
        projected = rotate(np.c_[frac * radius, radius, z], 90 * face)
        anchors = rotate(
            [[115.17, 115.17, 0], [-115.17, 115.17, 0], [0, 0, 138.5]], 90 * face
        )
        photos = []
        validity = []
        for i, control, mask in sources:
            colors, valid = samples(cams[i], anchors, control, mask, projected, {})
            photos.append(colors)
            validity.append(valid)
        base = photos[0].copy()
        valid = validity[0].copy()
        for j in range(1, len(photos)):
            rgb = photos[j]
            support = validity[j]
            overlap = validity[0] & support & (z > 5) & (z < 80)
            # Match low-frequency exposure per channel, preserving source detail.
            offset = np.median(photos[0][overlap] - rgb[overlap], axis=0)
            if face == 3 and j == 1:
                # The central western station and oblique station have different
                # exposures. Center the two on their overlap before selecting.
                base -= offset * 0.5
                rgb = rgb + offset * 0.5
            else:
                rgb = rgb + offset
            fill = (~valid) & support
            weight = fill.astype(float)
            if face == 3 and j == 1:
                weight = np.maximum(weight, support * np.clip((20 - z) / 6, 0, 1))
            if face == 3 and j == 2:
                # Favor the close camera only on the near, well-observed lower
                # blocks. Cross-fade through a broad region of common coverage.
                weight = np.maximum(
                    weight,
                    support
                    * np.clip((23 - z) / 8, 0, 1)
                    * np.clip((z - 2.4) / 2.5, 0, 1)
                    * np.clip((0.70 - abs(frac)) / 0.24, 0, 1),
                )
            base += weight[:, None] * (rgb - base)
            valid |= support
        if face == 3:
            # The far western exposure includes pronounced desert haze. Anchor
            # its midtone halfway to the median of the other three registered
            # sandstone faces, retaining side lighting and original contrast.
            reference = []
            for other in faces:
                mid = other[::19]
                mid = mid[(mid[:, 2] > 15) & (mid[:, 2] < 90)]
                reference.append(
                    (np.median(mid[:, 3:6], axis=0) * 0.28209479 + 0.5) * 255
                )
            region = valid & (z > 15) & (z < 90)
            shift = (
                np.median(reference, axis=0) - np.median(base[region], axis=0)
            ) * 0.55
            base += shift
        # Where all views are obscured retain only a per-course measured color.
        # Never extend adjacent pixel columns or stamp a photographed patch.
        missing = ~valid
        course = np.searchsorted(levels[1:], z, side="left").clip(0, 202)
        for k in np.unique(course[missing]):
            target = missing & (course == k)
            neighbors = valid & (abs(course - k) <= 2)
            if not np.any(neighbors):
                neighbors = valid
            base[target] = np.median(base[neighbors], axis=0)
        row[:, 3:6] = (np.clip(base, 0, 255) / 255 - 0.5) / 0.28209479
        faces.append(row)
        evidence.append(
            dict(
                face=["north", "east", "south", "west"][face],
                cameras=[s[0] for s in sources],
                direct=int(valid.sum()),
                unobserved=int(missing.sum()),
                total=len(row),
            )
        )
    # Ground panoramas cannot observe the summit surface. Its simple average
    # uses measured adjacent masonry; its geometry follows the truncated profile.
    cap = 115.17 * (1 - levels[-1] / 146.5)
    edge = np.linspace(-cap, cap, round(2 * cap / 0.237) + 1)
    x, y = np.meshgrid(edge, edge)
    row = np.zeros((x.size, 14), "f")
    row[:, :3] = np.c_[x.ravel(), y.ravel(), np.full(x.size, levels[-1])]
    row[:, 3:6] = np.median(faces[3][-400:, 3:6], axis=0)
    row[:, 6] = 4.4
    row[:, 7:10] = np.log([0.17, 0.17, 0.055])
    row[:, 10] = 1
    faces.append(row)
    cloud = np.concatenate(faces)
    with (out / "model.ply").open("wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex "
                + str(len(cloud))
                + "\n"
                + "".join("property float " + k + "\n" for k in FIELDS)
                + "end_header\n"
            ).encode()
        )
        cloud.astype("<f4").tofile(f)
    (out / "sources.json").write_text(
        json.dumps(
            dict(
                scene="Great Pyramid of Giza",
                geometry="Petrie Plate VIII northeast levels in inches × .0254; 203 distinct courses. Ideal square outlines and mean slope; individual block depth unknown.",
                faces=evidence,
                splats=len(cloud),
                summit_unobserved=len(row),
                cameras=manifest,
                heldout=11,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
