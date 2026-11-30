from register import *
from scipy.ndimage import map_coordinates, distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

r = json.loads((d / "registered-transform.json").read_text())
deg = np.deg2rad(r["rotation_degrees"])
rot = np.array([[np.cos(deg), np.sin(deg)], [-np.sin(deg), np.cos(deg)]])
tr = tri.copy()
tr[:, :, :2] = (tr[:, :, :2] - r["source_center"]) @ rot * r["scale"] + r["translation"]
tr[:, :, 2] *= r["scale"]
dem = np.asarray(Image.open(d / "cop30.tif")).astype("f")


def coords(xy):
    return np.array(ref) + xy / metric


def elev(xy):
    lon, lat = coords(xy).T
    return map_coordinates(dem, [(-13 - lat) * 3600, (lon + 73) * 3600], order=1)


def satellite(xy):
    lon, lat = coords(xy).T
    side = 256 * 2**14
    u = (lon + 180) / 360 * side
    v = (1 - np.arcsinh(np.tan(np.deg2rad(lat))) / np.pi) / 2 * side
    x0, y0 = 4889, 8795
    if not hasattr(satellite, "image"):
        satellite.image = np.vstack(
            [
                np.hstack(
                    [
                        np.asarray(Image.open(d / f"s2-14-{x}-{y}.jpg").convert("RGB"))
                        for x in range(x0, x0 + 3)
                    ]
                )
                for y in range(y0, y0 + 3)
            ]
        ).astype("f")
    return np.column_stack(
        [
            map_coordinates(
                satellite.image[:, :, i],
                [v - y0 * 256 - 0.5, u - x0 * 256 - 0.5],
                order=1,
                mode="nearest",
            )
            for i in range(3)
        ]
    )


# Subtract the same local vertical datum from architecture and regional elevation.
a = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
area = np.linalg.norm(a, axis=1) * 0.5
normal = a / (2 * np.maximum(area[:, None], 1e-8))
ground = (mats == 1) & (abs(normal[:, 2]) > 0.85) & (tr[:, :, 2].mean(1) > 1)
centroid = tr[ground].mean(1)
offset = np.median(elev(centroid[:, :2]) - centroid[:, 2])
tr[:, :, 2] += offset - 2400


def shp(p):
    return p.astype("f")


def surface():
    rng = np.random.default_rng(626)
    count = [
        (mats == 9, 940000),
        ((mats == 3) | (mats == 5), 440000),
        ((mats != 3) & (mats != 5) & (mats != 9), 700000),
    ]
    allp = []
    alln = []
    allmat = []
    allr = []
    large = []
    for sel, num in count:
        sel = (
            sel
            & (area > 0.00001)
            & ~(
                (mats == 1)
                & (tr[:, :, 2].min(1) < offset - 2400 + 0.2)
                & (np.ptp(tr[:, :, 2], axis=1) > 10)
            )
        )
        idx = np.flatnonzero(sel)
        ids = rng.choice(
            idx, num, p=area[idx].astype(float) / area[idx].sum(dtype=float)
        )
        t = tr[ids]
        vv = rng.random((num, 2))
        f = vv.sum(1) > 1
        vv[f] = 1 - vv[f]
        v = np.c_[1 - vv.sum(1), vv]
        large.append(
            (np.ptp(t[:, :, 2], axis=1) > 8)
            & (np.max(np.ptp(t[:, :, :2], axis=1), axis=1) > 40)
            & (np.abs(normal[ids, 2]) < 0.18)
        )
        allp.append(shp(np.einsum("ij,ijk->ik", v, t)))
        alln.append(normal[ids])
        allmat.append(mats[ids])
        allr.append(np.full(num, np.sqrt(area[idx].sum() / num) * 0.78, "f"))
    np.save(d / "plinth-mask.npy", np.concatenate(large))
    return (
        np.concatenate(allp),
        np.concatenate(alln),
        np.concatenate(allmat),
        np.concatenate(allr),
    )


def terrain():
    # Bounded ridge between the citadel, Huchuy Picchu and Huayna Picchu.
    # Densely sample the central ridge and use coarser samples for the adjacent
    # flanks. The Urubamba reaches about 1950 m here, below the former cutoff.
    xx, yy = np.meshgrid(np.arange(-530, 530, 1.8), np.arange(-365, 1280, 1.8))
    spine = np.c_[xx.ravel(), yy.ravel()]
    radii = [np.full(len(spine), 1.45)]
    ex, ny = np.meshgrid(np.arange(-1360, 1470, 4.8), np.arange(-260, 2200, 4.8))
    outer = np.c_[ex.ravel(), ny.ravel()]
    outside = (abs(outer[:, 0]) > 526) | (outer[:, 1] > 1276)
    outer = outer[outside]
    radii.append(np.full(len(outer), 3.9))
    xy = np.vstack([spine, outer])
    z = elev(xy) - 2400
    dx = (elev(xy + [3, 0]) - elev(xy - [3, 0])) / 6
    dy = (elev(xy + [0, 3]) - elev(xy - [0, 3])) / 6
    n = np.c_[-dx, -dy, np.ones(len(z))]
    n /= np.linalg.norm(n, axis=1)[:, None]
    return (
        np.c_[xy, z].astype("f"),
        n.astype("f"),
        satellite(xy),
        np.concatenate(radii).astype("f"),
    )


def source_colors(p, n, m):
    # The Ministry materials identify vegetation, cladding, sand and exposed rock.
    # Resample site-specific material color from actual references during the fit.
    palette = np.array(
        [
            [110, 108, 69],
            [111, 125, 63],
            [143, 136, 101],
            [129, 123, 101],
            [147, 140, 115],
            [113, 107, 83],
            [150, 148, 124],
            [147, 144, 120],
            [130, 123, 105],
            [156, 148, 124],
        ]
    )
    color = palette[m].astype(float)
    # Lit geometry uses the real face normal and a uniform diffuse sky component.
    nn = n.copy()
    nn[nn[:, 2] < -0.45] *= -1
    L = np.array([-0.64, -0.26, 0.72])
    shade = 0.73 + 0.27 * np.maximum(0, nn @ L)
    return color * shade[:, None]


def load_scene():
    p, n, m, radius = surface()
    c = source_colors(p, n, m)
    tp, tn, tc, ts = terrain()
    # Trim the coarser DEM under the Ministry terrace roofs. Blend surrounding DEM
    # to the detailed model at its observed outer edge, avoiding a floating plinth.
    gs = (m == 1) & (abs(n[:, 2]) > 0.7)
    u = np.floor(p[gs, :2]).astype(int)
    lo = u.min(0) - 2
    hi = u.max(0) + 3
    shape = (hi - lo + 1)[::-1]
    xz = np.full(shape, -np.inf, "f")
    ix = u - lo
    np.maximum.at(xz, (ix[:, 1], ix[:, 0]), p[gs, 2])
    grid = np.isfinite(xz).astype("uint8")
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((11, 11), "uint8"))
    iy, ix = np.nonzero(np.isfinite(xz))
    tree = cKDTree(np.c_[ix + lo[0] + 0.5, iy + lo[1] + 0.5])
    dist, nn = tree.query(tp[:, :2], workers=3)
    mapped = xz[iy[nn], ix[nn]]
    ix = np.rint(tp[:, :2] - lo).astype(int)
    ok = (ix.min(1) >= 0) & (ix[:, 0] < shape[1]) & (ix[:, 1] < shape[0])
    under = np.zeros(len(tp), bool)
    under[ok] = grid[ix[ok, 1], ix[ok, 0]] > 0
    weight = np.exp(-dist / 19)
    tp[:, 2] = tp[:, 2] * (1 - weight) + (mapped - 0.55) * weight
    # A southern hilltop rises above the overlook camera. Retain both measured
    # flanks, trimming the central foreground only south of the built site.
    # The local Ministry datum diverges from the 30 m DEM along the approach.
    # Under the southern overlook, blend the DEM from the nearest surveyed turf
    # to its measured value with distance. Only lower surfaces that would protrude.
    flank = np.exp(-np.maximum(dist - 4, 0) / 62) * np.clip((90 - tp[:, 1]) / 70, 0, 1)
    tp[:, 2] -= np.maximum(0, tp[:, 2] - (mapped - 1.0)) * flank
    keep = ~under
    tp = tp[keep]
    tn = tn[keep]
    tc = tc[keep]
    ts = ts[keep]
    return (
        np.concatenate([p, tp]),
        np.concatenate([n, tn]),
        np.concatenate([c, tc]),
        np.r_[radius, ts],
        len(p),
    )


if __name__ == "__main__":
    p, n, c, r, cut = load_scene()
    np.savez(d / "scene.npz", p=p, n=n, c=c.astype("u1"), radius=r, cut=cut)
    print("native datum", offset, "extents", p.min(0), p.max(0))
    print("peak", p[cut:][p[cut:, 2].argmax()])
