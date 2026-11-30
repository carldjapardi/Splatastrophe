"""Color observed portions of three existing SOG surfaces using registered ground photography."""

from pathlib import Path
import sys, copy, io, json, zipfile, hashlib
import cv2, numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "street_towers"))
from sog import ROOT as REPO, decode
from refine import bilinear


def get(name):
    record = json.loads(Path(__file__).with_name(name + ".json").read_text())
    return REPO / "web/public/models" / record["source_asset"]


ROOT = Path("/tmp/street-structures")
STAGE = Path("/tmp/photo-catalog")


def src(scene, i):
    d = STAGE / scene
    c = json.loads((d / f"v{i:02}.json").read_text())
    assert c["camera"]["copyright"] == "From the Owner, Photo by: Google"
    return np.array(Image.open(d / f"v{i:02}.jpg").convert("RGB")) / 255, c


def homography(uv, origin, photo):
    H = cv2.getPerspectiveTransform(np.float32(origin), np.float32(photo))
    q = uv @ H[:, :2].T + H[:, 2]
    return q[:, :2] / q[:, 2:]


def bridge_photo(p, idx):
    im, c = src("golden-gate-deck", idx)
    long, west, z = p.T
    cross = -west + 0.013 * long - 8
    scale = np.sqrt(1 + 0.105**2)
    e = (scale * (cross - 0.105 * long) - 16.1) / (1 + 0.105**2)
    n = long * scale + 0.105 * e
    m = c["camera"]
    eye = np.array(
        [
            (m["lng"] + 122.47830) * 111200 * np.cos(np.deg2rad(37.81993)),
            (m["lat"] - 37.81993) * 111200,
            5.0,
        ]
    )
    h, pi = np.deg2rad([c["heading"], c["pitch"]])
    ray = np.c_[e, n, z] - eye
    side = ray @ np.array([np.cos(h), -np.sin(h), 0])
    fwd = ray @ np.array([np.sin(h) * np.cos(pi), np.cos(h) * np.cos(pi), np.sin(pi)])
    u = 383.5 + c["focal"] * side / fwd
    u += 48 if idx == 1 else 38.5
    # Top and bottom west chords traced in each photo, excluding suspension cables above.
    if idx == 1:
        top = 313.6 + 0.2173 * u
        bottom = 336.5 + 0.2093 * u
    else:
        top = 179.0 + 0.5047 * u
        bottom = 206.3 + 0.4815 * u
    road = 81.68 - 0.0000152 * long**2
    t = np.clip((road - 0.58 - z) / 6.65, 0.01, 0.99)
    v = top + (bottom - top) * t
    uv = np.c_[u, v]
    x1, y1 = np.rint(uv).astype(int).T
    x1 = x1.clip(0, 767)
    y1 = y1.clip(0, 767)
    yy, xx = np.indices((768, 768))
    top0 = 313.6 + 0.2173 * xx if idx == 1 else 179 + 0.5047 * xx
    bot0 = 336.5 + 0.2093 * xx if idx == 1 else 206.3 + 0.4815 * xx
    eligible = (
        (im[:, :, 0] > im[:, :, 1] * 1.27)
        & (im[:, :, 0] > im[:, :, 2] * 1.26)
        & (im[:, :, 0] > 0.34)
        & (yy >= top0 - 1.3)
        & (yy <= bot0 + 1.0)
    )
    dist, nearest = distance_transform_edt(~eligible, return_indices=True)
    rgb = im[nearest[0, y1, x1], nearest[1, y1, x1]]
    good = (u > 10) & (u < 755) & (dist[y1, x1] < 4.2)
    return rgb, good, c


def bridge(p, rgb):
    q = p * 2000
    long, west, z = q.T
    road = 81.68 - 0.0000152 * long**2
    sel = (
        (abs(long) < 116)
        & (west > 12.45)
        & (west < 14.0)
        & (z < road - 0.30)
        & (z > road - 7.5)
    )
    ids = np.flatnonzero(sel)
    colors, ok, c = bridge_photo(q[ids], 1)
    check, ok2, c2 = bridge_photo(q[ids], 2)
    # Two boat positions independently see the same survey bays.
    consistent = ok
    ids = ids[consistent]
    target = colors[consistent]
    test = check[consistent]
    evaluate = ok2[consistent]
    out = 0.27 * rgb[ids] + 0.73 * target
    return (
        ids,
        out,
        dict(
            region="west main-span stiffening truss, deck-station range -116 to +116 m, between outer chords; roadway excluded",
            source=c,
            check=c2,
            independent_mae_before=float(
                abs(rgb[ids][evaluate] - test[evaluate]).mean() * 255
            ),
            independent_mae_after=float(
                abs(out[evaluate] - test[evaluate]).mean() * 255
            ),
            check_samples=int(evaluate.sum()),
        ),
    )


def visible(x, y, z, mask):
    ids = np.flatnonzero(mask)
    u = np.floor((y[ids] - y[ids].min()) * 1.6).astype(int)
    v = np.floor((z[ids] - z[ids].min()) * 1.6).astype(int)
    depth = np.full((v.max() + 1, u.max() + 1), -1e4)
    np.maximum.at(depth, (v, u), x[ids])
    depth = maximum_filter(depth, 3)
    return ids[x[ids] >= depth[v, u] - 1.5]


def palace(p, rgb):
    q = p * 300 + [165, -202, 0]
    x, y, z = q.T
    im, c = src("westminster", 3)
    # Project independently into the clock slab and the river-facing northern pavilion.
    # Only the eastmost surfaces at each along-wall/altitude bin are visible.
    tower = (x > 153) & (x < 185) & (y > -77.5) & (y < -66.5) & (z > 38) & (z < 64)
    towerids = visible(x, y, z, tower)
    sideids = visible(
        x, y, z, (x > 227) & (x < 240) & (y > -121) & (y < -84) & (z > 3.7) & (z < 27.7)
    )
    # Rectification controls: upper edge below pinnacles and the shaft bands below the dial.
    tower_uv = homography(
        q[towerids, 1:3],
        [[-77.5, 64], [-66.5, 64], [-66.5, 38], [-77.5, 38]],
        [[650, 181], [717, 177], [730, 306], [656, 310]],
    )
    side_uv = homography(
        q[sideids, 1:3],
        [[-121, 27.7], [-84, 27.7], [-84, 3.7], [-121, 3.7]],
        [[360, 367], [623, 351], [631, 532], [363, 537]],
    )
    ids = np.r_[towerids, sideids]
    uv = np.vstack([tower_uv, side_uv])
    color = bilinear(im, uv)
    valid = (color[:, 0] >= color[:, 2] * 0.99) & (color[:, 1] >= color[:, 2] * 0.96)
    ids = ids[valid]
    color = color[valid]
    # Normalize the overcast river photograph to the adjoining survey illumination.
    # Feather all four margins of each rectangle to avoid discontinuities in light level.
    num = int(valid[: len(towerids)].sum())
    fade = []
    adjusted = []
    for sl, lo, hi, low, high in [
        (slice(0, num), -77.5, -66.5, 38.0, 64.0),
        (slice(num, None), -121.0, -84.0, 3.7, 27.7),
    ]:
        ii = ids[sl]
        cc = color[sl]
        base = rgb[ii]
        factor = np.clip(
            np.std(base, axis=0) / np.maximum(0.03, np.std(cc, axis=0)), 0.85, 1.65
        )
        adjusted.append(
            np.clip(
                (cc - np.median(cc, axis=0)) * factor + np.median(base, axis=0) - 0.070,
                0,
                1,
            )
        )
        fade.extend(
            np.minimum.reduce(
                [
                    np.clip((y[ii] - lo) / 1.5, 0, 1),
                    np.clip((hi - y[ii]) / 1.5, 0, 1),
                    np.clip((z[ii] - low) / 2.5, 0, 1),
                    np.clip((high - z[ii]) / 2.5, 0, 1),
                ]
            )
        )
    blend = 0.82 * np.asarray(fade)[:, None]
    # Preserve the higher-resolution hands and numeral ring from the original river survey.
    dial = np.hypot((y[ids[:num]] + 71.4) / 3.45, (z[ids[:num]] - 53.0) / 3.62)
    blend[:num, 0] *= np.clip((dial - 0.70) / 0.45, 0.065, 1.0)
    out = (1 - blend) * rgb[ids] + blend * np.vstack(adjusted)
    # Independently rectified eastern dial from a second boat position east of Westminster Bridge.
    check_image = np.asarray(Image.open(ROOT / "west-photo/1.jpg").convert("RGB")) / 255
    uv2 = homography(
        q[towerids, 1:3],
        [[-77.5, 64], [-66.5, 64], [-66.5, 38], [-77.5, 38]],
        [[220, 236], [265, 232], [266, 330], [216, 336]],
    )
    tc = valid[: len(towerids)]
    check = bilinear(check_image, uv2[tc])
    num = int(tc.sum())
    checkcam = json.loads((ROOT / "west-photo/check-cameras.json").read_text())[1]
    return (
        ids,
        out,
        dict(
            check=checkcam,
            check_samples=num,
            independent_clock_mae_before=float(
                abs(rgb[ids[:num]] - check).mean() * 255
            ),
            independent_clock_mae_after=float(abs(out[:num] - check).mean() * 255),
            independent_centered_mae_before=float(
                abs(
                    (rgb[ids[:num]] - np.median(rgb[ids[:num]], axis=0))
                    - (check - np.median(check, axis=0))
                ).mean()
                * 255
            ),
            independent_centered_mae_after=float(
                abs(
                    (out[:num] - np.median(out[:num], axis=0))
                    - (check - np.median(check, axis=0))
                ).mean()
                * 255
            ),
            region="east elevation of northern river pavilion and the Elizabeth Tower upper shaft and clock slab",
            source=c,
            pavilion_samples=int(valid[len(towerids) :].sum()),
            clock_slab_samples=int(valid[: len(towerids)].sum()),
        ),
    )


def gate(p, rgb):
    x, y, z = p.T
    im, c = src("brandenburg-gate", 1)
    check, c2 = src("brandenburg-gate", 2)
    sel = (
        (x > -21.25)
        & (x < 12.0)
        & (y < -29.1)
        & (y > -31.9)
        & (z >= 14.0)
        & (z <= 17.02)
    )
    ix = np.flatnonzero(sel)
    world = [[-21.25, 17.02], [12, 17.02], [12, 14.0], [-21.25, 14.0]]
    uv = homography(
        p[ix][:, [0, 2]], world, [[139, 359], [595, 302], [590, 359], [154, 402]]
    )
    uv2 = homography(
        p[ix][:, [0, 2]], world, [[219, 323], [505, 335], [499, 362], [226, 351]]
    )
    a = bilinear(im, uv)
    b = bilinear(check, uv2)
    # Hold out the completely separate west camera, whose traffic signal covers the far right.
    clear = (abs(uv[:, 0] - 542) > 6) & (uv2[:, 0] < 466) & (a[:, 0] > a[:, 2] * 1.02)
    ix = ix[clear]
    a = a[clear]
    b = b[clear]
    # Match the source exposure to the existing survey for the continuous cornice.
    adj = np.clip((a - a.mean(0)) * 0.96 + np.median(rgb[ix], axis=0), 0, 1)
    out = 0.22 * rgb[ix] + 0.78 * adj

    def centered_err(vals):
        return float(
            abs((vals - np.median(vals, axis=0)) - (b - np.median(b, axis=0))).mean()
            * 255
        )

    return (
        ix,
        out,
        dict(
            region="west entablature above the six main colonnade columns, 14.0–17.02 m; excludes sculpture, lamppost and traffic signal",
            source=c,
            check=c2,
            check_samples=len(ix),
            independent_centered_mae_before=centered_err(rgb[ix]),
            independent_centered_mae_after=centered_err(out),
        ),
    )


def run(name, method):
    path = get(name)
    arch, p, raw, ids, rgb, tab = decode(path)
    sel, colors, rec = method(p, rgb)
    old = ids[sel].copy()
    ids[sel] = np.searchsorted((tab[:-1] + tab[1:]) / 2, colors).astype("uint8")
    changed = np.any(ids[sel] != old, axis=1)
    d = ROOT / name
    d.mkdir(exist_ok=True)
    dst = d / "model.sog"
    buf = io.BytesIO()
    Image.fromarray(raw).save(buf, format="WEBP", lossless=True, exact=True, method=4)
    with zipfile.ZipFile(dst, "w") as w:
        for e in arch.infolist():
            w.writestr(
                copy.copy(e),
                buf.getvalue() if e.filename == "sh0.webp" else arch.read(e),
            )
    with zipfile.ZipFile(dst) as w:
        assert all(w.read(e) == arch.read(e) for e in w.namelist() if e != "sh0.webp")
        assert np.array_equal(
            np.asarray(Image.open(io.BytesIO(w.read("sh0.webp")))), raw
        )
    rec.update(
        source_asset=path.name,
        selected=len(sel),
        changed=int(changed.sum()),
        total=len(p),
        sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
    )
    (d / "sources.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(name, rec, flush=True)


if __name__ == "__main__":
    for name, fn in [
        ("golden-gate-bridge", bridge),
        ("westminster", palace),
        ("brandenburg-gate", gate),
    ]:
        run(name, fn)
