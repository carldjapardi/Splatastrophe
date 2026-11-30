import numpy as np
from scipy.spatial.transform import Rotation


def rotate(p, deg):
    a = np.deg2rad(deg)
    return np.asarray(p) @ np.array(
        [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    )


def profile(name):
    if name == "giza":
        return 115.17, 138.5
    return 27.75, 30


def points(name):
    clouds = []
    step = 0.30 if name == "giza" else 0.095

    def side(a, b, side_id, limits=(0, 1), tag="wall"):
        # Parametrize an inclined or horizontal radial terrace patch between two square outlines.
        ra, za = a
        rb, zb = b
        u0, u1 = limits
        nu = int(np.ceil((u1 - u0) * 2 * max(ra, rb) / step)) + 1
        nv = int(np.ceil(np.hypot(ra - rb, za - zb) / step)) + 1
        u, v = np.meshgrid(np.linspace(u0, u1, nu), np.linspace(0, 1, nv))
        rad = ra + v * (rb - ra)
        x = (u * 2 - 1) * rad
        y = rad
        z = za + v * (zb - za)
        p = np.stack([x, y, z], 2).reshape(-1, 3)
        # For an inset stair remove obscured middle wall samples.
        if name == "castillo" and tag == "terrace":
            p = p[abs(p[:, 0]) > 3.97]
        normal = np.array([0, zb - za, ra - rb], float)
        normal /= np.linalg.norm(normal)
        ang = side_id * 90 + (16.5 if name == "castillo" else 0)
        store(
            rotate(p, ang), rotate(normal, ang), rotate([1, 0, 0], ang), side_id, step
        )

    def store(p, n, axis, s, spacing):
        if not len(p):
            return
        v = np.cross(n, axis)
        q = Rotation.from_matrix(np.stack([axis, v, n], 1)).as_quat()[[3, 0, 1, 2]]
        clouds.append(
            (
                p.astype("f"),
                np.tile(n, (len(p), 1)).astype("f"),
                np.tile(q, (len(p), 1)).astype("f"),
                np.full(len(p), s, np.uint8),
            )
        )

    def rect(p, a, b, n, s):
        p, a, b = [np.asarray(v, float) for v in (p, a, b)]
        nu = int(np.ceil(np.linalg.norm(a) / step)) + 1
        nv = int(np.ceil(np.linalg.norm(b) / step)) + 1
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
        q = p + u.reshape(-1, 1) * a + v.reshape(-1, 1) * b
        angle = s * 90 + (16.5 if name == "castillo" else 0)
        store(
            rotate(q, angle),
            rotate(n, angle),
            rotate(a / np.linalg.norm(a), angle),
            s,
            step,
        )

    if name == "giza":
        for s in range(4):
            # Truncated present-day profile; average course heights approximate lost or irregular blocks.
            h = 138.5
            levels = 203
            for i in range(levels):
                z0 = h * i / levels
                z1 = h * (i + 1) / levels
                r0 = 115.17 * (1 - z0 / 146.5)
                r1 = 115.17 * (1 - z1 / 146.5)
                side((r0, z0), (r0, z1), s)
                side((r0, z1), (r1, z1), s)
        cap = 115.17 * (1 - 138.5 / 146.5)
        rect([-cap, -cap, h], [cap * 2, 0, 0], [0, cap * 2, 0], [0, 0, 1], 0)
    else:
        for s in range(4):
            for i in range(9):
                z0 = i * 24 / 9
                z1 = (i + 1) * 24 / 9
                r0 = 27.75 - i * 18.5 / 9
                r1 = r0 - 18.5 / 9
                side((r0, z0), (r0 - 0.72, z1), s, tag="terrace")
                side((r0 - 0.72, z1), (r1, z1), s, tag="terrace")
            for i in range(91):
                z0 = i * 24 / 91
                z1 = (i + 1) * 24 / 91
                y0 = 31.35 - i * 22.1 / 91
                y1 = y0 - 22.1 / 91
                rect([-3.7, y0, z0], [7.4, 0, 0], [0, 0, z1 - z0], [0, 1, 0], s)
                rect([-3.7, y0, z1], [7.4, 0, 0], [0, y1 - y0, 0], [0, 0, 1], s)
            for edge in [-4.22, 3.7]:
                a = np.array([0, -22.1, 24])
                n = np.array([0, 24, 22.1]) / np.hypot(24, 22.1)
                rect([edge, 31.35, 0.35], [0.52, 0, 0], a, n, s)
                rect([edge + 0.26, 31.35, 0], a, [0, 0, 0.4], [1, 0, 0], s)
            # Solid cheek walls connect the projecting staircase to the terrace fronts.
            for sign in [-1, 1]:
                ys = np.linspace(9.25, 31.35, 274)
                zz = np.linspace(0, 24.35, 258)
                gy, gz = np.meshgrid(ys, zz)
                upper = (31.35 - gy) * 24 / 22.1 + 0.35
                sel = gz <= upper
                arr = np.c_[np.full(sel.sum(), sign * 4.22), gy[sel], gz[sel]]
                angle = s * 90 + 16.5
                store(
                    rotate(arr, angle),
                    rotate([sign, 0, 0], angle),
                    rotate([0, 1, 0], angle),
                    s,
                    step,
                )
            side((9.25, 24), (6.45, 24), s)
            side((6.45, 24), (6.45, 28.7), s)
            side((6.45, 28.7), (6.85, 29), s)
            side((6.85, 29), (6.85, 30), s)
        rect([-6.85, -6.85, 30], [13.7, 0, 0], [0, 13.7, 0], [0, 0, 1], 0)
    return tuple(np.concatenate([row[k] for row in clouds]) for k in range(4)), step


def controls(name):
    out = {}
    if name == "giza":
        for i, (x, y) in enumerate([[-1, 1], [1, 1], [1, -1], [-1, -1]]):
            out["b" + str(i)] = [115.17 * x, 115.17 * y, 0]
        out["t"] = [0, 0, 138.5]
    else:
        for i, (x, y) in enumerate([[-1, 1], [1, 1], [1, -1], [-1, -1]]):
            out["b" + str(i)] = rotate([27.75 * x, 27.75 * y, 0], 16.5)
            out["t" + str(i)] = rotate([6.85 * x, 6.85 * y, 30], 16.5)
        for s in range(4):
            for j, x in enumerate([-4.22, 4.22]):
                out[f"s{s}{j}"] = rotate([x, 31.35, 0.2], s * 90 + 16.5)
                out[f"u{s}{j}"] = rotate([x, 9.25, 24.25], s * 90 + 16.5)
    return out
