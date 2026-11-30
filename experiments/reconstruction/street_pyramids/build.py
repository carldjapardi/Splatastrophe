import json
import numpy as np, cv2
from scipy.spatial import cKDTree
from prep import D
from geom import points, rotate

# North, east, south, west. Each strip lists the pyramid silhouette and the stair rails.
# Gate all samples to the hand-traced photographed stone quads.
CAST = [
    (
        1,
        [[171, 355], [423, 355], [554, 350], [662, 344]],
        [[372, 237], [394, 237], [440, 239], [456, 241]],
        [[387, 220], [441, 225], [442, 237], [385, 234]],
    ),
    (
        2,
        [[272, 344], [436, 347], [526, 344], [616, 340]],
        [[392, 252], [406, 252], [441, 253], [459, 255]],
        [[401, 233], [445, 235], [446, 250], [399, 248]],
    ),
    (
        11,
        [[151, 362], [290, 366], [415, 363], [623, 349]],
        [[348, 261], [362, 261], [404, 258], [424, 258]],
        [[361, 242], [414, 240], [414, 257], [361, 259]],
    ),
    (
        4,
        [[145, 333], [328, 338], [432, 336], [562, 329]],
        [[343, 233], [355, 233], [399, 234], [412, 237]],
        [[357, 212], [403, 215], [403, 231], [357, 230]],
    ),
]
# Actual uncloaked face corners, peak centers. Models include surveyed truncation at summit.
GIZA = [
    (
        0,
        [[31, 345], [729, 280], [394, 186]],
        [[[295, 327], [510, 293], [526, 306], [295, 334]]],
    ),
    (
        2,
        [[49, 338], [585, 292], [389, 182]],
        [
            [[0, 244], [125, 239], [206, 279], [212, 302], [0, 342]],
            [[0, 335], [350, 306], [581, 290], [600, 310], [0, 363]],
        ],
    ),
    (
        8,
        [[217, 313], [530, 303], [386, 223]],
        [[[378, 292], [530, 286], [533, 310], [378, 312]]],
    ),
    (4, [[-461, 351], [1160, 322], [389, 160]], []),
]


def pano_sample(cam, uv, cache):
    src = cache.get(cam["i"])
    if src is None:
        src = cv2.imread(str(D / cam["folder"] / (cam["pano"] + ".jpg")))[:, :, ::-1]
        cache[cam["i"]] = src
    xx, yy = uv.T
    f = cam["focal"]
    vec = np.stack([(xx - 400) / f, -(yy - 300) / f, np.ones(len(xx))], 1) @ np.array(
        cam["rotation"]
    )
    yaw = np.arctan2(vec[:, 0], vec[:, 1]) - np.deg2rad(cam["source"]["heading"])
    el = np.arctan2(vec[:, 2], np.hypot(vec[:, 0], vec[:, 1]))
    h, w = src.shape[:2]
    x = (yaw / (2 * np.pi) + 0.5) * w % w
    y = (0.5 - el / np.pi) * h
    # Bilinear sampling in the original panorama, with longitude wrap.
    x0 = np.floor(x).astype(int) % w
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    dx = (x % 1)[:, None]
    dy = (y % 1)[:, None]
    return (1 - dy) * ((1 - dx) * src[y0, x0] + dx * src[y0, (x0 + 1) % w]) + dy * (
        (1 - dx) * src[y0 + 1, x0] + dx * src[y0 + 1, (x0 + 1) % w]
    )


def homo(pt, src, dst):
    H = cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))
    h = pt @ H[:, :2].T + H[:, 2]
    return h[:, :2] / h[:, 2:]


def project(cam, world):
    v = (world - cam["camera"]) @ np.array(cam["rotation"]).T
    return np.c_[
        400 + cam["focal"] * v[:, 0] / v[:, 2], 300 - cam["focal"] * v[:, 1] / v[:, 2]
    ]


def build(name):
    (world, norm, quat, faces), sp = points(name)
    v = np.empty((len(world), 14), dtype="<f4")
    v[:, :3] = world
    v[:, 6] = 4.25
    v[:, 7:10] = np.log([sp * 0.75, sp * 0.75, sp * 0.21])
    v[:, 10:] = quat
    cams = json.loads(
        (
            D / (name + ("-wide" if name == "castillo" else "-views")) / "cameras.json"
        ).read_text()
    )
    cache = {}
    evidence = []
    for s in range(4):
        pick = np.flatnonzero(faces == s)
        p = world[pick]
        angle = s * 90 + (16.5 if name == "castillo" else 0)
        local = rotate(p, -angle)
        x, y, z = local.T
        uv = np.zeros((len(p), 2))
        if name == "castillo":
            ix, bottom, top, temple = CAST[s]
            cam = cams[ix]
            bottom, top = np.array(bottom), np.array(top)
            body = z < 24.01
            # Restrict summit to the actually photographed vertical walls; top plane is inferred.
            templewall = ~body & (z < 29.99)
            cap = ~(body | templewall)
            for k, (left, right) in enumerate(
                [(50, 4.22), (4.22, -4.22), (-4.22, -50)]
            ):
                select = body & (x <= left) & (x > right)
                b = [27.75, 4.22, -4.22, -27.75]
                t = [9.25, 4.22, -4.22, -9.25]
                quad = [[b[k], 0], [b[k + 1], 0], [t[k + 1], 24], [t[k], 24]]
                uv[select] = homo(
                    np.c_[x[select], z[select]],
                    quad,
                    [bottom[k], bottom[k + 1], top[k + 1], top[k]],
                )
            uv[templewall] = homo(
                np.c_[x[templewall], z[templewall]],
                [[6.7, 30], [-6.7, 30], [-6.45, 24], [6.45, 24]],
                temple,
            )
            colors = pano_sample(cam, uv, cache)

            # No surveyed roof photograph. Use a single measured masonry median on the roof.
            # Preserve cool gray limestone in shade. Reject saturated blue sky and green leaves.
            def artifact(rgb):
                return (
                    ((rgb[:, 2] - rgb[:, 0] > 30) & (rgb[:, 2] - rgb[:, 1] > 12))
                    | ((rgb[:, 1] - rgb[:, 0] > 22) & (rgb[:, 1] - rgb[:, 2] > 8))
                    | (rgb.mean(1) > 232)
                )

            valid = ~artifact(colors) & ~cap
            # Shift only rejected border pixels horizontally into adjacent observed stone.
            # Maintain height, material detail and lighting along each terrace.
            chosen = valid.copy()
            for shift in [0.07, 0.15, 0.29, 0.45, 0.58]:
                ids = np.flatnonzero(~chosen & ~cap)
                if not len(ids):
                    break
                q = uv[ids].copy()
                axis = np.mean(top[1:3], axis=0) * (z[ids, None] / 24) + np.mean(
                    bottom[1:3], axis=0
                ) * (1 - z[ids, None] / 24)
                q[:, 0] += shift * (axis[:, 0] - q[:, 0])
                alt = pano_sample(cam, q, cache)
                ok = ~artifact(alt)
                colors[ids[ok]] = alt[ok]
                chosen[ids[ok]] = True
            colors[~chosen] = np.median(colors[valid], axis=0)
            med = np.median(colors[templewall], axis=0)
            colors[cap] = med
            # The hidden cheeks have no direct frontal observations; use local neutral stone.
            cheeks = (
                (abs(np.abs(x) - 4.22) < 0.001)
                & (y > 9.3)
                & (z < (31.35 - y) * 24 / 22.1 - 0.15)
            )
            gray = colors[cheeks].mean(1)
            colors[cheeks] = np.clip(med * 0.75 + gray[:, None] * 0.25, 0, 255)
            direct = valid & ~cheeks
        else:
            ix, observed, occlusions = GIZA[s]
            cam = cams[ix]
            observed = np.array(observed, float)
            # Register each face independently using its terminal base corners and summit;
            # preserve the physical pinhole foreshortening between these survey controls.
            anchors = rotate(
                [[115.17, 115.17, 0], [-115.17, 115.17, 0], [0, 0, 138.5]], angle
            )
            basis = project(cam, anchors)
            M = cv2.getAffineTransform(basis.astype("f"), observed.astype("f"))
            uv = project(cam, p) @ M[:, :2].T + M[:, 2]
            # Trim silhouette borders to prevent projecting sky or scaffolds from neighboring faces.
            peak = observed[2]
            width = np.linalg.norm(observed[1] - observed[0])
            uv[:, 0] = peak[0] + (uv[:, 0] - peak[0]) * 0.984
            uv[:, 1] += 0.6
            colors = pano_sample(cam, uv, cache)
            direct = np.ones(len(p), bool)
            for poly in occlusions:
                raster = np.zeros((600, 800), np.uint8)
                cv2.fillPoly(raster, [np.int32(poly)], 1)
                u, vv = np.rint(uv).astype(int).T
                direct &= ~raster[vv.clip(0, 599), u.clip(0, 799)].astype(bool)
            direct &= (
                (colors[:, 0] - colors[:, 2] > 9)
                & (colors[:, 0] > colors[:, 1])
                & (colors.mean(1) > 38)
                & (z < 135.0)
            )
            # Occluded lower south blocks are recovered from a second, southwest oblique source.
            if s == 2:
                c2 = cams[10]
                secondary = np.array([[393, 325], [502, 308], [391, 225]], float)
                # South face: local +x is west (left photo edge). The boat museum still covers its far edge.
                A = cv2.getAffineTransform(
                    project(c2, anchors).astype("f"), secondary.astype("f")
                )
                q = project(c2, p) @ A[:, :2].T + A[:, 2]
                cc = pano_sample(c2, q, cache)
                valid = (
                    (q[:, 0] < 460)
                    & (q[:, 1] < 323)
                    & (cc[:, 0] > cc[:, 2] * 1.035)
                    & (z < 137.8)
                )
                take = ~direct & valid
                colors[take] = cc[take]
                direct |= take
            missing = ~direct
            if missing.any():
                # Transfer the nearest visible same-elevation material on this face. Record every fallback.
                coords = np.c_[x, z * 2.8]
                # Reuse a contiguous lower patch at similar relative transverse position.
                # A nearest-edge extension alone produces long, flat streaks near the summit.
                lean = np.where(
                    z[missing] > 95, 0.76, np.where(z[missing] < 12, 1.0, 0.94)
                )
                zz = np.where(z[missing] < 12, z[missing] + 11, z[missing] * lean)
                xx = x[missing] * (1 - zz / 146.5) / (1 - z[missing] / 146.5) * 0.78
                _, nn = cKDTree(coords[direct]).query(np.c_[xx, zz * 2.8])
                colors[missing] = colors[direct][nn]
            # Avoid repeating stamped sky or ghosted high-contrast by viewer angle.
        v[pick, 3:6] = (np.clip(colors, 0, 255) / 255 - 0.5) / 0.28209479177387814
        evidence.append(
            dict(
                face=["north", "east", "south", "west"][s],
                primary_camera=ix,
                primary_source=cam["source"],
                photo_samples=int(direct.sum()),
                fallback_samples=int((~direct).sum()),
            )
        )
    out = D / (name + "-output")
    out.mkdir(exist_ok=True)
    fields = [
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
    with (out / "model.ply").open("wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex "
                + str(len(v))
                + "\n"
                + "".join("property float " + k + "\n" for k in fields)
                + "end_header\n"
            ).encode()
        )
        v.tofile(f)
    (out / "sources.json").write_text(
        json.dumps(dict(scene=name, splats=len(v), faces=evidence), indent=2)
    )
    print(name, len(v), evidence, flush=True)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        build(name)
