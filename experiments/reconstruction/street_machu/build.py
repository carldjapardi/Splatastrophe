"""Sample CAST's Temple of the Sun survey in its local coordinate frame."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image


def build(obj, out):
    vertices, faces = [], []
    with obj.open() as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append(list(map(float, line.split()[1:])))
            elif line.startswith("f "):
                faces.append([int(c.split("/")[0]) - 1 for c in line.split()[1:]])
    vertices = np.array(vertices)
    xyz = vertices[:, :3].copy()
    xyz -= (xyz.max(0) + xyz.min(0)) / 2
    xyz *= 0.001
    tris = xyz[np.array(faces)]
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(normal, axis=1) * 0.5
    rng = np.random.default_rng(732)
    n = 850000
    ids = rng.choice(len(faces), n, p=area / area.sum())
    uv = rng.random((n, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    bary = np.column_stack([1 - uv.sum(1), uv])
    pos = np.einsum("ij,ijk->ik", bary, tris[ids])
    col = np.einsum("ij,ijk->ik", bary, vertices[np.array(faces)[ids], 3:6]) / 255
    norm = normal[ids] / (2 * area[ids, None])
    base = np.where(abs(norm[:, 2:3]) > 0.95, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    side = np.cross(norm, base)
    side /= np.linalg.norm(side, axis=1)[:, None]
    rot = Rotation.from_matrix(
        np.stack([side, np.cross(norm, side), norm], axis=2)
    ).as_quat()
    radius = np.sqrt(area.sum() / n) * 0.85
    values = np.column_stack(
        [
            pos,
            (col - 0.5) / 0.28209479,
            np.full(n, 3.8),
            np.tile(np.log([radius, radius, radius * 0.24]), (n, 1)),
            rot[:, [3, 0, 1, 2]],
        ]
    ).astype("<f4")
    names = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    out.mkdir(exist_ok=True, parents=True)
    with (out / "model.ply").open("wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex "
                + str(n)
                + "\n"
                + "".join("property float " + k + "\n" for k in names)
                + "end_header\n"
            ).encode()
        )
        values.tofile(f)
    orbit = out / "orbit"
    (orbit / "images").mkdir(exist_ok=True, parents=True)
    frames = []
    for i, angle in enumerate([20, 65, 110, 155, 200, 245, 290, 335, 0, 90]):
        az = np.deg2rad(angle)
        pitch = np.deg2rad(22)
        back = np.array(
            [np.cos(az) * np.cos(pitch), np.sin(az) * np.cos(pitch), np.sin(pitch)]
        )
        side = np.cross([0, 0, 1], back)
        side /= np.linalg.norm(side)
        mat = np.eye(4)
        mat[:3, :3] = np.stack([side, np.cross(back, side), back], 1)
        mat[:3, 3] = back * 22
        tag = ("eval" if i < 8 else "train") + str(i)
        file = "images/" + tag + ".jpg"
        Image.new("RGB", (800, 600)).save(orbit / file)
        frames.append(
            dict(
                file_path=file,
                transform_matrix=mat.tolist(),
                w=800,
                h=600,
                cx=400,
                cy=300,
                fl_x=875,
                fl_y=875,
            )
        )
    (orbit / "transforms.json").write_text(
        json.dumps(dict(camera_model="OPENCV", frames=frames))
    )
    print(
        len(vertices), len(faces), "surface area", area.sum(), "tangent sigma", radius
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("obj", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.obj, a.out)
