"""Project measured exterior photographs onto visible bridge and tower surfaces."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.optimize import least_squares


def fit_camera(view):
    xyz = np.asarray(view["world"])
    pixels = np.asarray(view["pixels"])
    center = np.array([view["width"], view["height"]]) * 0.5
    width = view["width"]
    side = view["side"]
    # Coordinates are in fractions of the landmark extent. Eye heights and
    # viewing sectors constrain the focal-length ambiguity of nearly planar ties.
    bearing, radius, span, max_height = {
        "Pacific": (145, 1.1, 40, 0.05),
        "Bay": (-60, 1.8, 70, 0.06),
        "Presidio": (-155, 0.65, 35, 0.06),
        "Fort Point": (-172, 0.57, 15, 0.05),
        "northwest": (90, 2.4, 16, 0.17),
        "southeast": (-90, 1.5, 16, 0.10),
    }[side]
    is_tower = side in ("northwest", "southeast")
    target_height = 0.48 if is_tower else 0.065
    theta = np.deg2rad(bearing)
    eye = np.array([radius * np.cos(theta), radius * np.sin(theta), 0.015])
    forward = np.array([0, 0, target_height]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = cv2.Rodrigues(np.vstack([right, np.cross(forward, right), forward]))[
        0
    ].ravel()

    def unpack(params):
        angle, distance, height = params[3:6]
        origin = np.array([distance * np.cos(angle), distance * np.sin(angle), height])
        R = cv2.Rodrigues(params[:3])[0]
        return R, -R @ origin

    def residual(params):
        R, t = unpack(params)
        projected = xyz @ R.T + t
        return (
            projected[:, :2] / projected[:, 2:] * params[6] + center - pixels
        ).ravel()

    lo = [-np.inf] * 3 + [theta - np.deg2rad(span), 0.38, 0, width * 0.45]
    hi = [np.inf] * 3 + [
        theta + np.deg2rad(span),
        (3.6 if is_tower else 12),
        max_height,
        width * 12,
    ]
    fit = least_squares(
        residual,
        np.r_[rotation, theta, radius, 0.015, width * 1.2],
        bounds=(lo, hi),
        loss="linear",
        x_scale="jac",
        max_nfev=1200,
    )
    R, t = unpack(fit.x)
    rms = np.sqrt(np.mean(residual(fit.x).reshape(-1, 2) ** 2) * 2)
    if np.any((xyz @ R.T + t)[:, 2] <= 0) or rms > 0.023 * width:
        raise ValueError(
            f"Control points do not support the {side} camera ({rms:.1f}px)"
        )
    return rms, R, t, fit.x[-1]


def apply_views(scene, source, photos, output):
    views = json.loads(
        Path(__file__).with_name(f"{scene}-exterior-views.json").read_text()
    )
    data = PlyData.read(source)["vertex"].data.copy()
    xyz = np.column_stack([data[k] for k in "xyz"])
    dc = [f"f_dc_{i}" for i in range(3)]
    base = np.column_stack([data[k] for k in dc]) * 0.28209479 + 0.5
    accum = np.zeros_like(base)
    weight = np.zeros(len(xyz), dtype="f")
    reports = []
    for cam in views:
        image = np.asarray(
            Image.open(photos / "images" / cam["photo"]["name"]).convert("RGB")
        )
        h, w = image.shape[:2]
        error, rot, trans, focal = fit_camera(cam)
        world = xyz @ rot.T + trans
        # Work at the source photo's resolution; preserve genuine gaps in the lattice.
        uv = (world[:, :2] / world[:, 2:] * focal) / [cam["width"], cam["height"]] + 0.5
        uv *= [w, h]
        x, y = np.floor(uv).astype(int).T
        good = (world[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        idx = np.flatnonzero(good)
        zbuffer = np.full((h, w), np.inf, dtype="f")
        np.minimum.at(zbuffer, (y[idx], x[idx]), world[idx, 2])
        zbuffer = cv2.erode(zbuffer, np.ones((3, 3), np.uint8))
        tolerance = 0.006 if scene == "bridge" else 0.012
        idx = idx[world[idx, 2] <= zbuffer[y[idx], x[idx]] + tolerance]
        rgb = image[y[idx], x[idx]].astype("f") / 255
        red, green, blue = rgb.T
        if scene == "bridge":
            # Local color dominance excludes bay water, fog and sky behind thin steel.
            material = (
                (red > green * 1.12)
                & (red > blue * 1.18)
                & (base[idx, 0] > base[idx, 2] * 1.5)
            )
        else:
            # Exclude sky/vegetation transmitting through the actual open ironwork.
            material = (blue < red * 1.14) & (green < red * 1.09) & (rgb.mean(1) < 0.72)
        mask = idx[material]
        amount = np.clip((focal * w / cam["width"]) / world[mask, 2], 1, 12000)
        accum[mask] += amount[:, None] * rgb[material]
        weight[mask] += amount
        reports.append(
            dict(
                source=cam["photo"]["source"],
                side=cam["side"],
                rms_control_pixels=round(float(error), 3),
                reference_width=cam["width"],
                center=(-rot.T @ trans).tolist(),
                samples=len(mask),
            )
        )
    supported = weight > 0
    color = base.copy()
    color[supported] = (
        0.70 * accum[supported] / weight[supported, None] + 0.30 * base[supported]
    )
    for i, k in enumerate(dc):
        data[k] = (color[:, i] - 0.5) / 0.28209479
    PlyData([PlyElement.describe(data, "vertex")]).write(output)
    result = dict(points=len(data), photo_colored=int(supported.sum()), cameras=reports)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["bridge", "eiffel"])
    for arg in ("source", "photos", "output"):
        parser.add_argument(arg, type=Path)
    apply_views(**vars(parser.parse_args()))
