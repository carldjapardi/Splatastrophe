"""Register measured Eiffel surface samples and keep their geometry near resolved ironwork."""

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


def rotate(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def fuse(scan, lattice, output):
    actual = PlyData.read(scan)["vertex"].data.copy()
    beams = PlyData.read(lattice)["vertex"].data
    xyz = np.column_stack([actual[k] for k in "xyz"])
    target = np.column_stack([beams[k] for k in "xyz"])
    # Fit yaw, horizontal offset, scale and height from the middle structure;
    # ground, nearby vegetation and antennae carry no registration weight.
    band = (xyz[:, 2] > 0.13) & (xyz[:, 2] < 0.8)
    fixed = cKDTree(target[::4])
    sample = xyz[band][::97]
    offset = np.median(xyz[(xyz[:, 2] > 0.65) & (xyz[:, 2] < 0.82), :2], axis=0)
    sample = sample.copy()
    sample[:, :2] -= offset
    best = None
    for angle in np.deg2rad(np.arange(-45, 46, 3)):
        src = sample.copy()
        src[:, :2] = src[:, :2] @ rotate(angle).T
        for scale in (0.97, 1.0, 1.03):
            for dz in (-0.012, 0, 0.012):
                candidate = src * scale + [0, 0, dz]
                dist = fixed.query(candidate, workers=2)[0]
                score = np.mean(np.minimum(dist, 0.018))
                if best is None or score < best[0]:
                    best = (score, float(angle), scale, dz)
    cost, angle, scale, dz = best
    xyz[:, :2] = (xyz[:, :2] - offset) @ rotate(angle).T
    xyz *= scale
    xyz[:, 2] += dz
    tree = cKDTree(target)
    dist, idx = tree.query(xyz, workers=2)
    supported = (dist < 0.0018) & (xyz[:, 2] > 0.015) & (xyz[:, 2] < 1.001)
    samples = actual[supported]
    for i, k in enumerate("xyz"):
        samples[k] = xyz[supported, i]
    # Align tangent footprints to the corresponding beam. Limit the radius
    # so one scan sample cannot close the opening between neighboring struts.
    for k in ["rot_0", "rot_1", "rot_2", "rot_3"]:
        samples[k] = beams[k][idx[supported]]
    for k in ["scale_0", "scale_1", "scale_2"]:
        samples[k] = np.minimum(
            samples[k] + np.log(scale), beams[k][idx[supported]] + 0.12
        )
    # Prefer photographic samples where they cover a modeled surface.
    replaced = cKDTree(xyz[supported]).query(target, workers=2)[0] < 0.00065
    data = np.concatenate([beams[~replaced], samples])
    PlyData([PlyElement.describe(data, "vertex")]).write(output)
    result = dict(
        survey_points=len(samples),
        retained_lattice_points=int((~replaced).sum()),
        offset=offset.tolist(),
        yaw_degrees=float(np.rad2deg(angle)),
        scale=scale,
        z_offset=dz,
        trimmed_fit_distance=float(cost),
    )
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("scan", "lattice", "output"):
        parser.add_argument(field, type=Path)
    fuse(**vars(parser.parse_args()))
