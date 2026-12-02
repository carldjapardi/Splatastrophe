"""Build the playground's giant-cat splats and collider from the offline CB-13 cat.

Input: cat_v5.npz (400k flat surface splats baked from AI-retouched views of a low-poly
cat mesh; keys pos, quat (wxyz), scale, col (0..1 RGB), op, part: 0 body, 1 head, 2 tail,
3 right foreleg). Not kept in Git.

Output (web/public/models/):
  giant-cat-body-<hash>.sog   body, head and tail, decimated
  giant-cat-paw-<hash>.sog    right forearm and paw, decimated (rotates for the swipe)
  giant-cat.json              frame, elbow pivot, paw tip, convex collider hulls, asset names

Frame: height 1 (ground z = 0 to the top of the ears), x = y = 0 at the mesh origin between the
front paws and the haunches, faces +y, the cat's right side is +x. The runtime scales and yaws it.

Usage: python3 build_cat_assets.py cat_v5.npz ../../web/public/models
Needs numpy, scipy and `npx @playcanvas/splat-transform` (v3.13, run with -g cpu).
"""
import hashlib, json, os, subprocess, sys, tempfile
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

BODY_SPLATS = 60000
PAW_SPLATS = 12000
ALBEDO = 0.85      # the baked colours carry the retouch's studio light; match the tower's exposure
HULL_POINTS = 40   # vertices per convex collider hull
SPLAT_TRANSFORM = os.environ.get('SPLAT_TRANSFORM', 'npx -y @playcanvas/splat-transform@3.13.0').split()


def write_ply(path, P, Q, S, C, O):
    cols = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    arr = np.zeros(len(P), dtype=[(c, '<f4') for c in cols])
    fdc = (C - 0.5) / 0.28209479177387814
    for k, c in enumerate('xyz'):
        arr[c] = P[:, k]
    for k in range(3):
        arr[f'f_dc_{k}'] = fdc[:, k]
        arr[f'scale_{k}'] = np.log(np.maximum(S[:, k], 1e-7))
    O = np.clip(O, 1e-4, 1 - 1e-4)
    arr['opacity'] = np.log(O / (1 - O))
    for k in range(4):
        arr[f'rot_{k}'] = Q[:, k]
    header = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(P) + ''.join(f'property float {c}\n' for c in cols) + 'end_header\n'
    with open(path, 'wb') as f:
        f.write(header.encode())
        f.write(arr.tobytes())


def splat_transform(*args):
    subprocess.run([*SPLAT_TRANSFORM, '-w', '-g', 'cpu', *args], check=True, stdout=subprocess.DEVNULL)


def reduce_hull(points, n):
    hull = points[ConvexHull(points).vertices]
    if len(hull) <= n:
        return hull
    # Farthest-point sampling keeps the silhouette extremes.
    keep = [int(np.argmax(hull[:, 2]))]
    dist = np.linalg.norm(hull - hull[keep[0]], axis=1)
    while len(keep) < n:
        keep.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(hull - hull[keep[-1]], axis=1))
    return hull[keep]


def main(src, out_dir):
    d = np.load(src)
    pos = d['pos'].astype(np.float64)
    z0 = np.percentile(pos[:, 2], 0.5)
    H = pos[:, 2].max() - z0
    pos[:, 2] -= z0
    pos /= H
    scale = d['scale'] / H
    col = np.clip(d['col'] * ALBEDO, 0, 1)
    quat = d['quat'] / np.linalg.norm(d['quat'], axis=1, keepdims=True)
    op = d['op']
    part = d['part']
    # The right-foreleg label also caught a few chest and ground patches; keep the forearm itself
    # (within 0.075 of the elbow-to-paw axis) and leave the rest on the body.
    label = part == 3
    fore = pos[label]
    top = fore[:, 2].max()
    ring = fore[fore[:, 2] > top - 0.03]
    elbow = np.array([ring[:, 0].mean(), ring[:, 1].mean(), top])
    tip = fore[fore[:, 2] < np.percentile(fore[:, 2], 10)]
    paw = tip.mean(0)
    axis = paw - elbow
    along = np.clip((pos - elbow) @ axis / (axis @ axis), 0, 1)
    leg = label & (np.linalg.norm(pos - (elbow + along[:, None] * axis), axis=1) < 0.075)
    # Every plate saw the chest behind the forearm only in shadow (or not at all, kNN-filled), so it
    # turns dark once the paw lifts. Recolour it from the brighter fur just outside the forearm, and
    # give the forearm's unseen back the colour of its lit side.
    lum = col @ np.array([0.3, 0.59, 0.11])
    gap = cKDTree(pos[leg]).query(pos, k=1)[0]
    near = ~leg & (gap < 0.04)
    ring = ~leg & (gap >= 0.04) & (gap < 0.1)
    ring &= lum > np.percentile(lum[ring], 40)
    _, j = cKDTree(pos[ring]).query(pos[near], k=12)
    col[near] = col[ring][j].mean(1)
    # The sole faced the ground in every plate, so its colours are a flat grey kNN fill. Repaint the
    # lower paw as cream-white sock fur (ginger above the wrist), with soft pink toe pads on the sole.
    rng = np.random.default_rng(7)
    fur = rng.normal(0.0, 1.0, len(pos))
    streak = np.sin(55 * pos[:, 0] + 31 * pos[:, 1] + 3 * np.sin(40 * pos[:, 2])) * 0.5 + 0.5
    shade = 1.0 + 0.05 * fur + 0.07 * (streak - 0.5)           # fine fur flecks and streaks
    cream = np.array([0.97, 0.91, 0.80])
    ginger = np.array([0.80, 0.52, 0.28])
    sock = np.clip((0.15 - pos[:, 2]) / 0.08, 0, 1)             # 1 at the paw, 0 above the wrist
    sock = sock * sock * (3 - 2 * sock)
    base = cream * (1 - 0.18 * np.clip((pos[:, 2] - 0.06) / 0.1, 0, 1))[:, None]
    # ginger tabby markings bleed a little into the sock
    mark = np.clip(0.5 * (1 - sock) + 0.12 * streak, 0, 1)
    target = base * (1 - mark)[:, None] + ginger * mark[:, None]
    keep = (1 - sock)[:, None]
    col[leg] = (col * keep + target * (1 - keep) * shade[:, None])[leg]
    sole = leg & ((d['nrm'][:, 2] < -0.4) | (pos[:, 2] < 0.05))
    # Pads: a main pad toward the heel and four toe pads in an arc toward the front (+y), in the sole plane.
    c0 = pos[sole].mean(0)
    sx, sy = (pos[:, 0] - c0[0]), (pos[:, 1] - c0[1])
    rad = max(np.percentile(np.hypot(sx[sole], sy[sole]), 95), 1e-3)
    sx, sy = sx / rad, sy / rad
    pads = [(0.0, -0.25, 0.42, 0.34)] + [(x, y, 0.19, 0.19) for x, y in ((-0.58, 0.45), (-0.2, 0.74), (0.2, 0.74), (0.58, 0.45))]
    pad = np.zeros(len(pos))
    for x, y, rx, ry in pads:
        pad = np.maximum(pad, np.clip(1.3 - np.hypot((sx - x) / rx, (sy - y) / ry), 0, 1))
    pad = np.clip(pad, 0, 1) * (sole & (pos[:, 2] < 0.045))
    padcol = np.array([0.82, 0.58, 0.55])
    col[sole] = (cream * 0.95 * shade[:, None])[sole]
    # darker, fluffier rim so the sole is a pad on a furry foot and not a flat disc
    rim = np.clip((np.hypot(sx, sy) - 0.7) / 0.5, 0, 1)
    col[sole] *= (1 - 0.18 * rim[sole])[:, None]
    col[sole] = (col[sole] * (1 - 0.8 * pad[sole])[:, None] + padcol * (0.8 * pad[sole])[:, None] * (0.95 + 0.1 * streak[sole])[:, None])
    col = np.clip(col, 0, 1)
    # Feather the sole's outer ring so the foot ends in soft fur instead of a hard-edged disc.
    op = op.copy()
    op[sole] *= np.clip(1.15 - 1.2 * np.clip((np.hypot(sx, sy)[sole] - 0.75) / 0.45, 0, 1), 0.2, 1)
    lum = col @ np.array([0.3, 0.59, 0.11])
    dark = leg & (lum < 0.5)
    lit = leg & ~dark
    if dark.any():
        _, j = cKDTree(pos[lit]).query(pos[dark], k=8)
        col[dark] = col[lit][j].mean(1)
    # The upper end of the forearm also stays on the body, so lifting the paw leaves an elbow, not a hole.
    stub = leg & (pos[:, 2] > top - 0.05)
    body = ~leg | stub

    with tempfile.TemporaryDirectory() as tmp:
        names = {}
        for name, mask, count in (('body', body, BODY_SPLATS), ('paw', leg, PAW_SPLATS)):
            raw, dec, sog = (os.path.join(tmp, f'{name}{s}') for s in ('.ply', '_d.ply', '.sog'))
            write_ply(raw, pos[mask], quat[mask], scale[mask], col[mask], op[mask])
            splat_transform(raw, '-d', str(count), dec)
            splat_transform(dec, sog)
            data = open(sog, 'rb').read()
            names[name] = f'giant-cat-{name}-{hashlib.sha256(data).hexdigest()[:12]}.sog'
            for old in os.listdir(out_dir):
                if old.startswith(f'giant-cat-{name}-') and old.endswith('.sog'):
                    os.remove(os.path.join(out_dir, old))
            open(os.path.join(out_dir, names[name]), 'wb').write(data)

    still = ~leg
    hulls = {
        'body': reduce_hull(pos[still & (part != 1) & (pos[:, 2] < 0.62)], HULL_POINTS),
        'head': reduce_hull(pos[still & ((part == 1) | (pos[:, 2] >= 0.62))], HULL_POINTS),
    }
    meta = {
        'source': 'CB-13 cat_v5.npz: low-poly cat mesh, multi-view renders, AI retouch, per-plate head pose, baked surface splats',
        'frame': 'height 1, ground z 0, faces +y, right side +x',
        'splats': {'body': BODY_SPLATS, 'paw': PAW_SPLATS},
        'assets': {k: f'models/{v}' for k, v in names.items()},
        'albedo': ALBEDO,
        'elbow': [round(float(v), 4) for v in elbow],
        'paw': [round(float(v), 4) for v in paw],
        # Collider radius of the forearm capsule: the paw tip's horizontal reach (the part label
        # also catches a few chest splats higher up, so the wider bands overstate it).
        'pawRadius': round(1.25 * float(np.percentile(np.linalg.norm(tip[:, :2] - tip[:, :2].mean(0), axis=1), 90)), 4),
        'bounds': [[round(float(v), 4) for v in pos[body].min(0)], [round(float(v), 4) for v in pos[body].max(0)]],
        'hulls': {k: [round(float(v), 4) for v in h.ravel()] for k, h in hulls.items()},
    }
    with open(os.path.join(out_dir, 'giant-cat.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ('assets', 'elbow', 'paw', 'pawRadius', 'bounds')}))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
