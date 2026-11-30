"""Convert Joseph Azzam's photo-textured Al-Khazneh scan into surface Gaussians."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from mesh import load

FIELDS = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()


def build(d, count):
    vertex, texture, triangles = load(d)
    xyz = vertex[:, :3]
    # RealityCapture exported an upright z-up scene; normalize only its extent.
    lo, hi = np.percentile(xyz, [0.05, 99.95], axis=0)
    scale = hi[2] - lo[2]
    center = (lo + hi) / 2
    center[2] = lo[2]
    indices = triangles[:, ::2]
    uvindices = triangles[:, 1::2]
    pts = xyz[indices]
    cross = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    area = np.linalg.norm(cross, axis=1) * 0.5
    tex = cv2.imread(str(d / "petra_u1_v1.png"))[:, :, ::-1]
    h, w = tex.shape[:2]
    rng = np.random.default_rng(3891)
    ids = rng.choice(
        len(area), size=count, p=area.astype(float) / np.sum(area, dtype=float)
    )
    sigma = 0.82 * np.sqrt(np.sum(area, dtype=float) / count) / scale
    with (d / "model.ply").open("wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex "
                + str(count)
                + "\n"
                + "".join("property float " + k + "\n" for k in FIELDS)
                + "end_header\n"
            ).encode()
        )
        for ix in np.array_split(ids, 24):
            uv = rng.random((len(ix), 2))
            flip = uv.sum(1) > 1
            uv[flip] = 1 - uv[flip]
            bary = np.c_[1 - uv.sum(1), uv]
            pos = (np.einsum("ij,ijk->ik", bary, pts[ix]) - center) / scale
            tc = np.einsum("ij,ijk->ik", bary, texture[uvindices[ix]])
            px = (tc[:, 0] % 1) * w - 0.5
            py = ((1 - tc[:, 1]) % 1) * h - 0.5
            x = np.floor(px).astype(int)
            y = np.floor(py).astype(int)
            dx = (px - x)[:, None]
            dy = (py - y)[:, None]
            rgb = (1 - dy) * (
                (1 - dx) * tex[y % h, x % w] + dx * tex[y % h, (x + 1) % w]
            ) + dy * (
                (1 - dx) * tex[(y + 1) % h, x % w] + dx * tex[(y + 1) % h, (x + 1) % w]
            )
            normal = cross[ix] / (2 * area[ix, None])
            ref = np.where(abs(normal[:, 2:3]) > 0.94, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
            side = np.cross(normal, ref)
            side /= np.linalg.norm(side, axis=1)[:, None]
            quat = Rotation.from_matrix(
                np.stack([side, np.cross(normal, side), normal], axis=2)
            ).as_quat()[:, [3, 0, 1, 2]]
            row = np.column_stack(
                [
                    pos,
                    (rgb / 255 - 0.5) / 0.28209479,
                    np.full(len(ix), 4.2),
                    np.broadcast_to(np.log([sigma, sigma, sigma * 0.24]), (len(ix), 3)),
                    quat,
                ]
            )
            row.astype("<f4").tofile(f)
    (d / "coordinates.json").write_text(
        json.dumps(
            dict(
                center=center.tolist(),
                scale=scale,
                gaussians=count,
                triangles=len(indices),
                vertices=len(vertex),
                texture=[w, h],
                sigma_tangent=sigma,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--count", type=int, default=2650000)
    a = p.parse_args()
    build(a.directory, a.count)
