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
PAW_SPLATS = 7000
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
    # The sole faced the ground in every plate; give it the white sock colour.
    sole = leg & ((d['nrm'][:, 2] < -0.4) | (pos[:, 2] < 0.012))
    sock = leg & ~sole & (lum >= np.percentile(lum[leg], 70))
    col[sole] = 0.35 * col[sole] + 0.65 * col[sock].mean(0)
    lum = col @ np.array([0.3, 0.59, 0.11])
    dark = leg & (lum < 0.7 * np.median(lum[leg]))
    lit = leg & ~dark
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
