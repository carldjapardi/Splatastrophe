"""Join the Trevi scan, orthophoto, mapped walls and Via Poli photography.

The input is the unquantized output of trevi_streetview/build.py. Source ranges
are part of that reproducible file format. The public front sculpture, street
photo, true courtyards and survey party-wall gaps are preserved.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import Delaunay, cKDTree
import trimesh


SCAN = slice(0, 1307687)
ROOF = slice(1358045, 1382291)
OLD_WEST = slice(1382291, 1393227)
SURVEY = slice(1393227, 1477602)
PHOTO = slice(1477602, 2136620)
SH = .28209479177387814


def xyz(data):
    return np.column_stack([data[k] for k in 'xyz'])


def colors(data):
    return np.column_stack([data[f'f_dc_{k}'] for k in range(3)]) * SH + .5


def surfels(dtype, points, normals, rgb, scale):
    result = np.empty(len(points), dtype=dtype)
    for i, key in enumerate('xyz'):
        result[key] = points[:, i]
        result[f'f_dc_{i}'] = (np.clip(rgb[:, i], 0, 1) - .5) / SH
    quat = np.column_stack((1 + normals[:, 2], -normals[:, 1],
                             normals[:, 0], np.zeros(len(points))))
    lengths = np.linalg.norm(quat, axis=1)
    quat[lengths < 1e-8] = [0, 1, 0, 0]
    quat /= np.linalg.norm(quat, axis=1)[:, None]
    for i in range(4):
        result[f'rot_{i}'] = quat[:, i]
    result['opacity'] = 3.6
    for i, ratio in enumerate((1., 1., .29)):
        result[f'scale_{i}'] = np.log(np.asarray(scale) * ratio)
    return result


def native_faces(path, dtype):
    """Reinstate actual textured mesh faces removed by the original size cutoff."""
    scene = trimesh.load_scene(path, process=False)
    rng = np.random.default_rng(381)
    batches = []
    counts = {'roof': 0, 'corner': 0, 'basin': 0, 'rockwork': 0}
    for node in sorted(scene.graph.nodes_geometry):
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        vert = trimesh.transform_points(mesh.vertices, transform)[:, [0, 2, 1]]
        vert[:, 1] *= -1
        vert[:, 2] += 7.5
        triangles = vert[mesh.faces]
        x, y, z = triangles.mean(axis=1).T
        cross = np.cross(triangles[:, 1] - triangles[:, 0],
                         triangles[:, 2] - triangles[:, 0])
        double_area = np.linalg.norm(cross, axis=1)
        normal = cross / np.maximum(double_area[:, None], 1e-10)
        edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
        valid = (edges.max(axis=1) > .85) & (edges.max(axis=1) < 2.4)
        valid &= np.all((triangles >= [-14.3, -17., 0.]) &
                        (triangles <= [15.2, 17., 25.1]), axis=(1, 2))
        regions = {
            'roof': (x > 7.0) & (z > 19.1) & (z < 22.4) & (abs(normal[:, 2]) > .72),
            'corner': (x > 6.4) & (x < 9.6) & (y > 14.9) &
                      (z > 6.2) & (z < 19.85) & (abs(normal[:, 1]) > .65),
            'basin': (x < 2) & (z > 3.9) & (z < 6.35) & (abs(normal[:, 2]) > .68)
                     & (((x + 2.5) / 10.6)**2 + (y / 14.05)**2 < 1.0),
            'rockwork': (x > 1.) & (x < 7.) & (y > 6.) & (y < 13.) & (z > 3.6) & (z < 8.5),
        }
        for name, region in regions.items():
            counts[name] += int(np.sum(valid & region))
        allowed = valid & np.logical_or.reduce(list(regions.values()))
        ids = np.flatnonzero(allowed)
        if not len(ids):
            continue
        ids = np.repeat(ids, np.ceil(double_area[ids] * 430).astype(int))
        r = rng.random((len(ids), 2))
        r[r.sum(axis=1) > 1] = 1 - r[r.sum(axis=1) > 1]
        weights = np.column_stack((1 - r.sum(axis=1), r))
        pts = np.einsum('ij,ijk->ik', weights, triangles[ids])
        uv = np.einsum('ij,ijk->ik', weights, mesh.visual.uv[mesh.faces[ids]])
        atlas = np.asarray(mesh.visual.material.baseColorTexture.convert('RGB'))
        tex = np.clip(uv, 0, 1) * [atlas.shape[1] - 1, atlas.shape[0] - 1]
        tex[:, 1] = atlas.shape[0] - 1 - tex[:, 1]
        u, v = np.rint(tex).astype(int).T
        batches.append(surfels(dtype, pts, normal[ids], atlas[v, u] / 255., .032))
    return np.concatenate(batches), counts


def fit_roof(data, pos, stats):
    """Extend the two plane families visible in both the scan and the orthophoto."""
    measured = pos[SCAN]
    tile = measured[(measured[:, 0] > 7.25) & (measured[:, 2] > 19.05) &
                    (measured[:, 2] < 22.45)]
    roof = pos[ROOF].copy()
    step = .075
    lo = roof[:, :2].min(axis=0) - .65
    hi = roof[:, :2].max(axis=0) + .65
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    xy = np.column_stack((gx.ravel(), gy.ravel()))
    from scipy.ndimage import distance_transform_edt
    rim = cKDTree(roof[:, :2]).query(xy)[0].reshape(gx.shape) < .145
    depth = distance_transform_edt(rim) * step
    ij = np.rint((roof[:, :2] - lo) / step).astype(int)
    inset = np.maximum(0, depth[ij[:, 1], ij[:, 0]] - .12)
    # Sample scan lanes where the slope faces the front. The original crest
    # and trim are excluded, as are the white flat terrace and central court.
    lanes = ((abs(tile[:, 1] - 10.) < 1.4) | (abs(tile[:, 1] + 10.) < 1.35))
    lanes &= (tile[:, 0] > 8.1) & (tile[:, 0] < 11.8)
    centers = np.arange(8.3, 11.75, .3)
    heights = [np.median(tile[lanes & (abs(tile[:, 0] - c) < .15), 2]) for c in centers]
    slope = float(np.polyfit(centers, heights, 1)[0])
    eave = float(np.median(roof[:, 2]))
    delta = np.minimum(inset * slope, 2.42)
    # Only the brown hip-roof wings continuous with actual scan ridges are extended.
    # Both stop before the separate flat service roofs visible in the orthophoto.
    x, y = roof[:, :2].T
    wing = (((y > 4.) & (x < 22.05)) | ((y < -1.15) & (x < 21.05)))
    hill = np.where(wing, delta, 0.)
    tree = cKDTree(tile[:, :2])
    ds, nn = tree.query(roof[:, :2], k=17)
    scan_z = np.median(tile[nn, 2], axis=1)
    # Ease out of the measured scan edge rather than producing a vertical break.
    blend = np.clip(1 - ds[:, 8] / 2.2, 0, 1)
    blend *= np.clip((x - 7.3) / .9, 0, 1)
    new_z = (eave + hill) * (1 - blend) + scan_z * blend
    roof[:, 2] = np.maximum(eave - .07, new_z)
    data['z'][ROOF] = roof[:, 2]
    # Orient the actual roof samples to their local fitted height gradient.
    idx = cKDTree(roof[:, :2]).query(roof[:, :2], k=18)[1]
    diff = roof[idx] - roof[idx].mean(axis=1)[:, None, :]
    normals = np.linalg.eigh(diff.transpose(0, 2, 1) @ diff)[1][:, :, 0]
    normals *= np.where(normals[:, 2:3] < 0, -1, 1)
    rot = surfels(data.dtype, roof, normals, colors(data[ROOF]), .105)
    for name in ('rot_0', 'rot_1', 'rot_2', 'rot_3'):
        data[name][ROOF] = rot[name]
    stats['roof_fit'] = dict(measured_tile_pitch=float(slope), modified=int(np.sum(abs(new_z - eave) > .01)),
                             max_rise=float(new_z.max()-eave), supported_seam=int(np.sum((ds[:, 8] < .55) & wing)))
    return roof


def eave_strip(data, roof, pos):
    """Close the documented ortho inset against the independently mapped eave."""
    wall = pos[SURVEY]
    wall = wall[wall[:, 2] > wall[:, 2].max() - .06]
    tree = cKDTree(roof[:, :2])
    dist, nn = tree.query(wall[:, :2])
    ok = (dist > .13) & (dist < .82)
    inside = roof[nn[ok]]
    outside = wall[ok].copy()
    outside[:, 2] = np.median(pos[ROOF, 2])
    parts = []
    for t in np.linspace(.10, .99, 11):
        q = (1-t)*inside + t*outside
        n = np.tile([0., 0., 1.], (len(q), 1))
        parts.append(surfels(data.dtype, q, n, colors(data[ROOF][nn[ok]]), .080))
    return np.concatenate(parts), float(np.median(dist[ok]))


def west_join(data, pos, stats):
    photo = pos[PHOTO]
    side = np.polyfit(photo[::230, 0], photo[::230, 1], 1)
    tree = cKDTree(photo[::4][:, [0, 2]])
    for tag, sl in [('old_photo', OLD_WEST), ('native_edge', SCAN), ('wall', SURVEY)]:
        # The independent photograph takes precedence only where it actually
        # observed this plane. Native front relief and stone cornices stay intact.
        part = pos[sl]
        sel = (part[:, 0] > 7.3) & (part[:, 1] > 15.02) & (part[:, 2] < 19.39)
        ids = np.flatnonzero(sel)
        pp = part[ids]
        ds = tree.query(pp[:, [0, 2]])[0]
        y = np.polyval(side, pp[:, 0])
        if tag == 'wall':
            amount = np.clip(1 - ds / .90, 0, 1) * np.clip((y - pp[:, 1] - .04), 0, .48)
        else:
            amount = -np.clip(1 - ds / .15, 0, 1) * np.clip(pp[:, 1] - y + .028, 0, .28)
        data['y'][sl][ids] += amount
        stats[tag + '_adjusted'] = int(np.sum(abs(amount) > .005))
    # Join just the remaining narrow front return. Front edge comes from scan
    # sections at each height. No points extend beyond either measured endpoint.
    scan = pos[SCAN]
    source = (scan[:, 0] > 6.3) & (scan[:, 0] < 8.75) & (scan[:, 1] > 15.25)
    sp = scan[source]
    sc = colors(data[SCAN][source])
    st = cKDTree(sp[:, [0, 2]])
    out = []
    for h in np.arange(6.4, 19.4, .046):
        face = sp[(abs(sp[:, 2]-h) < .12) & (abs(sp[:, 1]-np.polyval(side, sp[:, 0])) < .22)]
        end = photo[(abs(photo[:, 2] - h) < .028), 0]
        if len(face) < 8 or not len(end):
            continue
        left, right = np.percentile(face[:, 0], 12), end.min()
        if right <= left or right-left > 1.7:
            continue
        x = np.arange(left, right, .044)
        uv = np.column_stack((x, np.full(len(x), h)))
        ds, ix = st.query(uv, k=5)
        use = (ds[:, 0] > .065) & (ds[:, 0] < .62)
        if not np.any(use):
            continue
        uv = uv[use]
        w = 1 / (ds[use] + .025)**2
        w /= w.sum(axis=1)[:, None]
        rgb = (sc[ix[use]] * w[:, :, None]).sum(axis=1)
        q = np.column_stack((uv[:, 0], np.polyval(side, uv[:, 0])-.022, uv[:, 1]))
        out.append(surfels(data.dtype, q, np.tile([0., 1., 0.], (len(q), 1)), rgb, .045))
    return np.concatenate(out) if out else np.empty(0, dtype=data.dtype)


def basin_infill(data, pos):
    """Local interpolation inside measured, three-sided gaps in the stone apron."""
    s = pos[SCAN]
    x, y, z = s.T
    water = ((x + 2.5)/7.2)**2 + (y/10.4)**2
    sel = (x < 1.8) & (abs(y) < 15.85) & (z > 4.12) & (z < 6.32) & (water > 1.03)
    sel &= ((x + 2.5) / 10.6)**2 + (y / 14.05)**2 < 1.0
    pts = s[sel]
    rgb = colors(data[SCAN][sel])
    # Use one top-visible sample per 12 cm cell to keep true rail overhangs
    # separate from the horizontal steps. Delaunay rejects extrapolation.
    xy = np.floor(pts[:, :2] / .12).astype(int)
    order = np.argsort(-pts[:, 2])
    _, pick = np.unique(xy[order], axis=0, return_index=True)
    pp = pts[order[pick]]
    cc = rgb[order[pick]]
    triangulation = Delaunay(pp[:, :2])
    gx, gy = np.meshgrid(np.arange(-14.1, 1.8, .045), np.arange(-15.8, 15.8, .045))
    q = np.column_stack((gx.ravel(), gy.ravel()))
    tri = triangulation.find_simplex(q)
    dist = cKDTree(pts[:, :2]).query(q)[0]
    ok = (tri >= 0) & (dist > .072) & (dist < .49)
    q, tri = q[ok], tri[ok]
    corners = pp[triangulation.simplices[tri]]
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-12)
    ok = (longest < 1.16) & (np.ptp(corners[:, :, 2], axis=1) < .32) & (normal[:, 2] > .83)
    q, tri, normal = q[ok], tri[ok], normal[ok]
    f = triangulation.transform[tri]
    weight = np.einsum('ijk,ik->ij', f[:, :2], q-f[:, 2])
    weight = np.column_stack((weight, 1-weight.sum(axis=1)))
    idx = triangulation.simplices[tri]
    q3 = np.einsum('ij,ijk->ik', weight, pp[idx])
    cl = np.einsum('ij,ijk->ik', weight, cc[idx])
    return surfels(data.dtype, q3, normal, cl, .043)


def join(input_path, source_mesh, output_path):
    data = PlyData.read(input_path)['vertex'].data.copy()
    if len(data) != PHOTO.stop:
        raise ValueError('Expected the original component order and 2,136,620 unquantized splats')
    pos = xyz(data)
    if np.ptp(pos[ROOF, 2]) > .001 or np.ptp(pos[PHOTO, 1]) > .12:
        raise ValueError('Roof or Street View components differ from source geometry')
    stats = {}
    restored, stats['restored_native_triangles'] = native_faces(source_mesh, data.dtype)
    roof = fit_roof(data, pos, stats)
    eaves, stats['median_original_eave_gap'] = eave_strip(data, roof, pos)
    seam = west_join(data, pos, stats)
    apron = basin_infill(data, pos)
    stats['added'] = dict(measured_faces=len(restored), roof_to_eave=len(eaves),
                          west_return=len(seam), bounded_apron=len(apron))
    result = np.concatenate([data, restored, eaves, seam, apron])
    PlyData([PlyElement.describe(result, 'vertex')]).write(output_path)
    stats['output_points'] = len(result)
    stats['source_mesh_sha256'] = hashlib.sha256(Path(source_mesh).read_bytes()).hexdigest()
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('source_mesh', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(join(args.input, args.source_mesh, args.output), indent=2))
