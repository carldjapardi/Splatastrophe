"""Bake irregular fracture groups in the packed SOG's original splat order."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def centers(source):
    with ZipFile(source) as archive:
        meta = json.loads(archive.read('meta.json'))
        means = meta['means']
        images = []
        for name in means['files']:
            with Image.open(io.BytesIO(archive.read(name))) as image:
                images.append(np.asarray(image.convert('RGB')).reshape(-1, 3)[:meta['count']])
        quantized = images[0] + 256 * images[1].astype(np.uint16)
        low, high = np.array(means['mins']), np.array(means['maxs'])
        coord = low + (high - low) * quantized / 65535
        return np.sign(coord) * np.expm1(np.abs(coord))


def warped_positions(points, scale, rng):
    # Continuous distortions at three wavelengths roughen fracture faces. Apply
    # the same field to seeds and splats so adjacent pieces still fit at rest.
    coords = points / scale
    warped = coords.copy()
    for frequency, amplitude in [(2.7, .30), (7.1, .14), (16.9, .065)]:
        basis, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        direction, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        phase = rng.uniform(0, 2 * np.pi, size=3)
        warped += amplitude * np.sin(frequency * (coords @ basis) + phase) @ direction
    return warped


def bake(source, target):
    xyz = centers(source)
    rng = np.random.default_rng(271828)
    height = np.ptp(xyz[:, 2])
    warped = warped_positions(xyz, height * .075, rng)
    # Sample from the observed surface. Nearby seeds make chips, while sparse
    # regions retain larger slabs. The reference solver still controls release.
    seeds = rng.choice(len(xyz), size=850, replace=False)
    _, parent = cKDTree(warped[seeds]).query(warped)
    members = np.argsort(parent, kind='stable')
    groups = np.split(members, np.cumsum(np.bincount(parent, minlength=len(seeds)))[:-1])
    labels = np.zeros((len(xyz), 2), dtype='<u2')
    geometry = []

    def piece(indices):
        pivot = xyz[indices].mean(axis=0)
        extent = np.abs(xyz[indices] - pivot).max(axis=0)
        geometry.append([*pivot, 0., *extent, 0., -1., -1., -1., -1.])
        return len(geometry) - 1

    secondary = 0
    for group in groups:
        if not len(group):
            continue
        root = piece(group)
        labels[group] = root
        if len(group) < 700 or rng.random() > .57:
            continue
        count = rng.integers(3, 8)
        sources = rng.choice(group, size=count, replace=False)
        _, children = cKDTree(warped[sources]).query(warped[group])
        for child in np.unique(children):
            labels[group[children == child], 1] = piece(group[children == child])
        secondary += 1
    # Build a downward-only support graph on the observed surface. Keep
    # several lower contacts across a piece's footprint to allow short spans.
    roots = np.unique(labels[:, 0])
    pivots = np.array(geometry)[roots, :3]
    root_z = pivots[:, 2]
    sample = np.arange(0, len(xyz), 4)
    xy_tree = cKDTree(xyz[sample, :2])
    foundation = xyz[:, 2].min() + .046 * height
    for group in groups:
        if not len(group) or xyz[group, 2].min() < foundation:
            continue
        root = labels[group[0], 0]
        center = geometry[root][:3]
        lower = root_z < center[2] - height * .006
        # Probe the lower half of the fragment at actual splat positions.
        probes = group[xyz[group, 2] <= center[2]]
        if not len(probes):
            continue
        votes = []
        for i in probes[::max(1, len(probes)//24)]:
            points = sample[xy_tree.query_ball_point(xyz[i, :2], r=.037*height)]
            if not len(points):
                continue
            dz = xyz[i, 2] - xyz[points, 2]
            candidates = (dz >= 0) & (dz < .6*height) & np.isin(labels[points, 0], roots[lower])
            if candidates.any():
                below = points[candidates]
                distance = ((xyz[below] - xyz[i])**2).sum(axis=1)
                votes.append(labels[below[distance.argmin()], 0])
        if votes:
            ids, counts = np.unique(votes, return_counts=True)
            contacts = ids[np.argsort(-counts)[:4]]
            geometry[root][8:8+len(contacts)] = contacts
        elif lower.any():
            # A roof or cornice can span a gap in the photographed surface.
            # Approximate its bearings with the nearest lower fragment centers.
            delta = pivots[lower] - center
            delta[:, 2] *= .55
            nearest = np.argsort(np.sum(delta**2, axis=1))[:2]
            geometry[root][8:8+len(nearest)] = roots[lower][nearest]
    header = struct.pack('<4sII', b'WFR2', len(xyz), len(geometry))
    digest = hashlib.sha256(source.read_bytes()).digest()
    data = header + digest + np.asarray(geometry, dtype='<f4').tobytes() + labels.tobytes()
    target.write_bytes(gzip.compress(data, mtime=0))
    print(f'{len(groups)} primary groups, {secondary} subdivide on impact, {len(geometry)} total records')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sog', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    bake(args.sog, args.output)
