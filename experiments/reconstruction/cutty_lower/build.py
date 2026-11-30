"""Build the surveyed Cutty Sark hull directly in the native exterior PLY frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, minimum_filter
from plyfile import PlyData, PlyElement

from gallery import PHOTOS, fit, hull_points, project, read_image
from lines import CENTER_Y, grid, keel_z, NATIVE_PER_M, stations


def splats(points, normals, rgb, sigmas):
    q = np.column_stack(
        (1 + normals[:, 2], -normals[:, 1], normals[:, 0], np.zeros(len(points)))
    )
    q[np.linalg.norm(q, axis=1) < 1e-7] = [0.0, 1.0, 0.0, 0.0]
    q /= np.linalg.norm(q, axis=1)[:, None]
    scales = np.log(np.column_stack((sigmas, sigmas, 0.31 * sigmas)))
    names = [
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    raw = np.column_stack(
        (
            points,
            (np.clip(rgb, 0, 255) / 255.0 - 0.5) / 0.28209479177,
            np.full(len(points), 3.6),
            scales,
            q,
        )
    )
    return (
        np.ascontiguousarray(raw.astype("<f4"))
        .view([(s, "<f4") for s in names])
        .ravel()
    )


def material_samples(images, world, normals):
    # The bottom photo sees real Muntz-metal plates, but does not localize
    # individual plates longitudinally. Preserve its broad directional material
    # values here without stamping or repeating its fasteners on unseen areas.
    copper = read_image(images, 104134135)
    target = world[:, 1]
    lobe = np.clip(abs(normals[:, 2]), 0, 1)
    x = np.rint(321 + np.sign(target) * (63 + (1 - lobe) * 144)).astype(int)
    y = np.rint(58 + lobe * 98).astype(int)
    c = cv2.GaussianBlur(copper.astype("f"), (0, 0), 20)[y, x]
    # The side-facing plates are measured in the independent broadside capture,
    # cropped well within one actual metal face and away from the draft marks.
    side = read_image(images, 109497889)
    side_rgb = np.median(side[65:150, 140:245].reshape(-1, 3), axis=0)
    w = np.clip(1 - lobe * 1.6, 0, 1)[:, None]
    c = (1 - w) * c + w * side_rgb
    gloss = 0.90 + 0.10 * abs(normals[:, 1])
    c *= gloss[:, None]
    # The gallery photographs place the black strake at approximately 20 ft.
    above = np.clip((world[:, 2] - 6.10) / 0.24, 0, 1)[:, None]
    black = read_image(images, 113760333)
    black_rgb = np.median(black[147:157, 246:274].reshape(-1, 3), axis=0)
    return c * (1 - above) + black_rgb * above


def geometry():
    g = grid(1031, 157)
    sides = []
    qnorm = []
    areas = []
    for sign in [-1, 1]:
        a = g.copy()
        a[:, :, 1] = CENTER_Y + sign * g[:, :, 1]
        dv, du = np.gradient(a, axis=(0, 1))
        n = np.cross(du, dv)
        length = np.linalg.norm(n, axis=-1)
        n /= np.maximum(length[:, :, None], 1e-12)
        if np.median(n[:, :, 1]) * sign < 0:
            n *= -1
        sides.append(a.reshape(-1, 3))
        qnorm.append(n.reshape(-1, 3))
        areas.append(
            np.maximum(np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1)).ravel()
        )
    # Flat keel bottom is measured by the transverse frame, including a finite
    # width. It joins both sampled sides along the full measured keel length.
    k = g[0]
    tt = np.linspace(-1.0, 1.0, 9)
    bb = np.repeat(k[None, :, :], len(tt), axis=0)
    bb[:, :, 1] = CENTER_Y + tt[:, None] * k[None, :, 1]
    sides.append(bb.reshape(-1, 3))
    qnorm.append(np.tile([0.0, 0.0, -1.0], (bb.shape[0] * bb.shape[1], 1)))
    areas.append(np.full(bb.shape[0] * bb.shape[1], 0.00079))
    pos = np.concatenate(sides)
    normal = np.concatenate(qnorm)
    world = np.column_stack(
        (
            pos[:, 0] * 64,
            (pos[:, 1] - CENTER_Y) * 64,
            (pos[:, 2] - keel_z(pos[:, 0])) * 64,
        )
    )
    return pos, normal, np.clip(0.80 * np.concatenate(areas), 0.00060, 0.0018), world, g


def build(images, output, pose_file=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    valid_pose = json.loads(Path(pose_file).read_text()) if pose_file else {}
    pos, n, scale, world, g = geometry()
    base = material_samples(images, world, n)
    accum = np.zeros_like(base)
    total = np.zeros(len(base))
    counts = {}
    records = {}
    shape = hull_points()
    for photo_id, rec in PHOTOS.items():
        if str(photo_id) in valid_pose:
            prior = valid_pose[str(photo_id)]
            pose = np.array(prior["pose"])
            error = np.array(prior["draft_error_px"])
        else:
            pose, error = fit(rec, shape)
        records[photo_id] = dict(pose=pose.tolist(), draft_error_px=error.tolist())
        if np.median(error) > 8:
            continue
        im = read_image(images, photo_id)
        u, z = project(world, pose, [rec["width"], rec["height"]])
        pix = np.rint(u).astype(int)
        h, w = im.shape[:2]
        mask = np.zeros((h, w), "uint8")
        cv2.fillPoly(mask, [np.array(rec["mask"], dtype="i")], 1)
        # Clip the separately visible gallery shoring/stanchions.
        if photo_id == 113760333:
            cv2.fillPoly(
                mask,
                [
                    np.array(
                        [
                            [0, 227],
                            [68, 194],
                            [173, 157],
                            [173, 172],
                            [72, 219],
                            [0, 281],
                        ],
                        "i",
                    )
                ],
                0,
            )
        distance = distance_transform_edt(mask)
        x = pix[:, 0].clip(0, w - 1)
        y = pix[:, 1].clip(0, h - 1)
        good = (z > 0.3) & (pix[:, 0] == x) & (pix[:, 1] == y) & (distance[y, x] > 2.5)
        # Include all geometry in the depth buffer so invisible reverse sides never inherit imagery.
        geometric = (z > 0.3) & (pix[:, 0] == x) & (pix[:, 1] == y)
        buf = np.full((h, w), np.inf, "f")
        np.minimum.at(buf, (y[geometric], x[geometric]), z[geometric])
        nearest = minimum_filter(buf, size=3)
        rays = pose[:3] - world
        ray_len = np.linalg.norm(rays, axis=1)
        cosine = np.sum(rays * n, axis=1) / np.maximum(ray_len, 1e-8)
        conf = np.clip((cosine - 0.12) / 0.50, 0, 1) * np.clip(
            (distance[y, x] - 2.5) / 14, 0, 1
        )
        # Projected gallery photo geometry is reliable near its surveyed draft
        # line. Cap the far, heavily foreshortened area; do not project roof or shoring.
        conf *= np.clip(
            (world[:, 0] - (5.0 if photo_id == 109497889 else 9.0)) / 8.0, 0, 1
        )
        conf *= good & (z - nearest[y, x] < 0.24)
        selected = conf > 0.01
        counts[photo_id] = int(selected.sum())
        accum += im[y, x].astype(float) * conf[:, None]
        total += conf
    direct = total > 0.04
    blend = np.clip(total, 0, 1)
    rgb = (
        base * (1 - blend[:, None])
        + accum / np.maximum(total[:, None], 1e-10) * blend[:, None]
    )
    data = splats(pos, n, rgb, scale)
    PlyData([PlyElement.describe(data, "vertex")]).write(output / "hull.ply")
    np.save(output / "hull-grid.npy", g)
    deck = g[-1]
    np.savez(
        output / "deck.npz",
        port=np.column_stack((deck[:, 0], CENTER_Y + deck[:, 1], deck[:, 2])),
        starboard=np.column_stack((deck[:, 0], CENTER_Y - deck[:, 1], deck[:, 2])),
    )
    (output / "hull-record.json").write_text(
        json.dumps(
            dict(
                splats=len(data),
                registered_photo_points=int(direct.sum()),
                photo_contributions=counts,
                source_poses=records,
                full_beam_m=float(2 * g[:, :, 1].max() * 64),
                longitudinal_length_m=float(np.ptp(g[:, :, 0]) * 64),
                bounds=[pos.min(0).tolist(), pos.max(0).tolist()],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--poses", type=Path)
    args = ap.parse_args()
    build(args.images, args.output, args.poses)
