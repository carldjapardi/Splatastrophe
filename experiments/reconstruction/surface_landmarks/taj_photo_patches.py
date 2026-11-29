"""Resample calibrated Taj photographs on a depth-supported grid in landmark space."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from experiments.reconstruction.clock_surface_splats import camera_project
from experiments.reconstruction.westmount_surface.fill_gaps import FIELDS

# Front, east, west, then the close northern portal. Use one exposure per patch.
VIEWS = [("0_06", 1920), ("2_21", 1450), ("6_13", 1450), ("4_00", 1080)]


def add_patches(surface, cameras, originals, archived, output, gate=False):
    base = PlyData.read(surface)["vertex"]
    rows = np.column_stack([base[f] for f in FIELDS]).astype("f")
    xyz = rows[:, :3].copy()
    if gate:
        records = json.loads(cameras.read_text())
        frames = {str(i): f for i, f in enumerate(records)}
        views = [("0", 1600), ("1", 1600)]
    else:
        frames = {
            Path(f["file_path"]).stem: f
            for f in json.loads((cameras / "transforms.json").read_text())["frames"]
        }
        views = VIEWS
    support = np.ones(len(xyz), bool)
    painted = np.zeros(len(xyz), bool)
    additions = []
    for suffix, width in views:
        stem = suffix if gate else "train_" + suffix
        path = originals / (stem + ".jpg")
        if gate:
            path = originals / frames[stem]["photo"]["image"]
        elif not path.exists():
            path = archived / (stem + ".jpg")
        f = dict(frames[stem])
        with Image.open(path) as photo:
            height = round(width * photo.height / photo.width)
            rgb = np.asarray(
                photo.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            )
        for key in ("fl_x", "cx"):
            f[key] *= width / f["w"]
        for key in ("fl_y", "cy"):
            f[key] *= height / f["h"]
        x, y, z, cam = camera_project(xyz, f)
        valid = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1) & (z > 0)
        ids = np.flatnonzero(valid)
        u, v = x[ids].round().astype(int), y[ids].round().astype(int)
        # All four photographs have a blue sky. Only use it as negative evidence
        # above the platform and away from the roofline's antialiased edge.
        red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
        sky = (blue > red + 9) & (blue > green + 2)
        sky_inner = cv2.erode(sky.astype("uint8"), np.ones((5, 5), "uint8")).astype(
            bool
        )
        if suffix in ("0_06", "2_21"):
            support[ids[(xyz[ids, 2] > 0.24) & sky_inner[v, u]]] = False
        depth = np.full((height, width), np.inf, "f")
        np.minimum.at(depth, (v, u), z[ids])
        holes, nearest = distance_transform_edt(
            ~np.isfinite(depth), return_indices=True
        )
        depth = depth[tuple(nearest)]
        # Median in image space suppresses isolated depth outliers without crossing
        # the silhouettes of the towers. The source photo retains its full contrast.
        smooth = cv2.medianBlur(depth, 5)
        unit = 18 if gate else 1
        threshold = np.abs(depth - smooth) < 0.045 * unit
        depth = np.where(threshold, 0.15 * depth + 0.85 * smooth, depth)
        source_mask = (
            np.ones((height, width), bool)
            if gate
            else np.asarray(
                Image.open(cameras / f["mask_path"])
                .convert("L")
                .resize((width, height), Image.Resampling.NEAREST)
            )
            > 127
        )
        eligible = (holes < 4.7) & ~sky & source_mask
        if gate:
            # Keep the original shaded interiors and open lanes. Only project
            # the colonnade, frieze and sculpture on its exposed face.
            vegetation = (green > red + 10) & (green > blue + 18)
            eligible &= ~vegetation
        near = (
            (z[ids] <= depth[v, u] + 0.075 * unit)
            & eligible[v, u]
            & (xyz[ids, 2] > 0.155 * unit)
            & support[ids]
        )
        take = ids[near & ~painted[ids]]
        rows[take, 3:6] = (
            rgb[y[take].round().astype(int), x[take].round().astype(int)] / 255.0 - 0.5
        ) / 0.28209479
        painted[take] = True
        yy, xx = np.nonzero(eligible)
        uv = np.column_stack((xx, yy)).astype("f")
        k = np.array([[f["fl_x"], 0, f["cx"]], [0, f["fl_y"], f["cy"]], [0, 0, 1]], "f")
        uv = cv2.undistortPoints(
            uv.reshape(-1, 1, 2),
            k,
            np.array([f.get("k1", 0), f.get("k2", 0), 0, 0], "f"),
        ).reshape(-1, 2)
        ds = depth[yy, xx]
        local = (
            np.column_stack((uv[:, 0], -uv[:, 1], -np.ones(len(uv), "f"))) * ds[:, None]
        )
        pose = np.asarray(f["transform_matrix"], "f")
        pos = local @ pose[:3, :3].T + cam
        nearest_dist, idx = cKDTree(xyz).query(pos, k=1, workers=2)
        take = (pos[:, 2] > 0.165 * unit) & (nearest_dist < 0.023 * unit) & support[idx]
        if suffix == "4_00":
            # The northern panorama contains pedestrians at the foot of the porch.
            take &= pos[:, 2] > 0.26
        idx = idx[take]
        patch = rows[idx].copy()
        # Offset by half a sample toward its supporting camera, for stable sorting.
        patch[:, :3] = pos[take] + (cam - pos[take]) * 0.00012
        patch[:, 3:6] = (rgb[yy[take], xx[take]] / 255.0 - 0.5) / 0.28209479
        step = ds[take] / f["fl_x"]
        patch[:, 7:9] = np.log((0.87 * step)[:, None])
        patch[:, 9] = np.log(0.53 * step)
        patch[:, 6] = 3.7
        additions.append(patch)
        print(stem, len(patch), flush=True)
    rows[:, 7:9] += np.log(1.45)
    rows[:, 9] = np.maximum(rows[:, 9], rows[:, 7] + np.log(0.2))
    combined = np.ascontiguousarray(np.vstack([rows[support], *additions]))
    rec = combined.view([(k, "<f4") for k in FIELDS]).ravel()
    PlyData([PlyElement.describe(rec, "vertex")]).write(output)
    print("Retained base and total:", support.sum(), len(rec), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["surface", "cameras", "originals", "archived", "output"]:
        p.add_argument(key, type=Path)
    p.add_argument("--gate", action="store_true")
    add_patches(**vars(p.parse_args()))
