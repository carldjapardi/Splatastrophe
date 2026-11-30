"""Count bright pixels in open bridge bays away from projected structural samples."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData


def measure(directory):
    data = PlyData.read(directory / "before.ply")["vertex"]
    xyz = np.column_stack([data[k] for k in "xyz"]) * 2000
    radius = np.exp(data["scale_0"]) * 2000
    x, y, z = xyz.T
    framing = (abs(radius - 0.92) > 0.005) | (abs(abs(x) - 625.1) < 8.5)
    cable = xyz[(abs(radius - 0.79) < 0.005) & (y > 0)]
    cable = cable[np.argsort(cable[:, 0])]
    deck = xyz[(abs(radius - 0.52) < 0.005) & (abs(y - 0.06) < 0.02)]
    deck = deck[np.argsort(deck[:, 0])]
    scenes = json.loads((directory / "orbit/transforms.json").read_text())
    report = []
    for k, frame in enumerate(scenes["frames"][:4]):
        pose = np.array(frame["transform_matrix"])
        eye = pose[:3, 3] * 2000
        axes = pose[:3, :3]
        h, w = frame["h"], frame["w"]
        f = frame["fl_x"]
        cam = (xyz[framing] - eye) @ axes
        u = np.rint(w / 2 - f * cam[:, 0] / cam[:, 2]).astype(int)
        v = np.rint(h / 2 + f * cam[:, 1] / cam[:, 2]).astype(int)
        visible = (cam[:, 2] < 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        steel = np.zeros((h, w), np.uint8)
        steel[v[visible], u[visible]] = 1
        steel = cv2.dilate(
            steel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
        vv, uu = np.mgrid[:h, :w]
        ray = (
            np.stack([(uu - w / 2) / f, -(vv - h / 2) / f, -np.ones_like(uu)], axis=-1)
            @ axes.T
        )
        hit = eye + (-eye[1] / ray[:, :, 1:2]) * ray
        station, height = hit[:, :, 0], hit[:, :, 2]
        gap = (
            (abs(station) > 598)
            & (abs(station) < 983)
            & (abs(abs(station) - 625.1) > 11)
        )
        gap &= height > np.interp(station, deck[:, 0], deck[:, 2]) + 4
        gap &= (height < np.interp(station, cable[:, 0], cable[:, 2]) - 4) & (
            steel == 0
        )
        row = {"view": k, "bay_pixels": int(gap.sum())}
        for name in ["before", "repaired"]:
            image = cv2.imread(
                str(directory / f"{name}-views" / f"eval-render-{k:05d}.png")
            )
            row[name] = int(
                np.sum(
                    gap
                    & (image[:, :, 2] > 40)
                    & (image[:, :, 2] > 1.4 * image[:, :, 0])
                )
            )
        report.append(row)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    print(json.dumps(measure(ap.parse_args().directory), indent=2))
