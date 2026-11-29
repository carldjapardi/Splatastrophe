"""Measure bridge coverage against reserved north-tower LiDAR returns and modeled hanger centerlines."""

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


def coverage(distance, cutoff):
    return dict(
        probes=len(distance),
        within_radius=int(np.sum(distance <= cutoff)),
        radius_m=cutoff,
        p95_m=float(np.quantile(distance, 0.95)),
        max_m=float(distance.max()),
    )


def model(source):
    rows = PlyData.read(source)["vertex"]
    xyz = np.column_stack([rows[k] for k in "xyz"]) * [2000, -2000, 2000]
    return xyz, np.exp(rows["scale_0"]) * 2000


def survey_probes(path):
    data = np.load(path, mmap_mode="r")
    east, north, z = data[:, :3].T
    x = (north - 0.105 * east) / np.hypot(1, 0.105)
    y = (east + 0.105 * north + 16.1) / np.hypot(1, 0.105) - (0.013 * x - 8)
    foot = (x > 614) & (x < 635.6) & (abs(y) < 21.4) & (z > 3) & (z < 29)
    steel = (
        (x > 617) & (x < 633.2) & (abs(y) > 9) & (abs(y) < 18.5) & (z >= 29) & (z < 226)
    )
    ids = np.flatnonzero((foot | steel) & (data[:, 4] != 7) & (data[:, 4] != 18))
    xyz = np.c_[x[ids], y[ids], z[ids]]
    reserved = ids % 5 == 0
    probes = xyz[reserved]
    _, first = np.unique(np.floor(probes / 0.30), axis=0, return_index=True)
    probes = probes[first]
    # Limit the diagnostic to survey returns supported by a local neighborhood.
    distance = cKDTree(xyz[~reserved]).query(probes, k=12, workers=2)[0]
    return probes[distance[:, -1] < 0.9]


def compare(source, baseline, candidate):
    probes = survey_probes(source)
    regions = dict(
        north_footing=(probes[:, 2] < 29),
        north_steel_below_deck=(probes[:, 2] >= 29) & (probes[:, 2] < 65),
        north_steel_deck_band=(probes[:, 2] >= 65) & (probes[:, 2] < 83),
        north_steel_above_deck=probes[:, 2] >= 83,
    )
    report = {}
    for label, path in [("before", baseline), ("after", candidate)]:
        xyz, _ = model(path)
        tower = xyz[abs(xyz[:, 0] - 625) < 30]
        distance = cKDTree(tower).query(probes, workers=2)[0]
        report[label] = {
            name: coverage(distance[region], 0.8) for name, region in regions.items()
        }
    return report


def hangers(source):
    # Work in uncompressed exported coordinates to identify the hanger and
    # main cable samples at their known radii. The two cable planes are 26.5 m apart.
    xyz, radius = model(source)
    deck = xyz[(abs(xyz[:, 1] - 0.06) < 0.001) & (xyz[:, 2] > 40)]
    deck = deck[np.argsort(deck[:, 0])]
    cable = xyz[np.isclose(radius, 0.79, atol=0.001)]
    shaft = xyz[np.isclose(radius, 0.52, atol=0.001)]
    distances = []
    lines = 0
    for side in (-13.25, 13.25):
        cord = cable[abs(cable[:, 1] - side) < 0.001]
        cord = cord[np.argsort(cord[:, 0])]
        plane = shaft[abs(shaft[:, 1] - side) < 0.001]
        for station in np.arange(-64, 65) * 15.24:
            low = np.interp(station, deck[:, 0], deck[:, 2]) + 0.40
            high = np.interp(station, cord[:, 0], cord[:, 2])
            if high <= low:
                continue
            loc = plane[
                (abs(plane[:, 0] - station) < 0.001) & (plane[:, 2] >= low - 0.25)
            ]
            line = np.linspace(low, high, max(2, int((high - low) / 0.2) + 1))
            # Include cable itself so the final partial interval is measured.
            support = np.r_[loc[:, 2], high]
            distances.extend(cKDTree(support[:, None]).query(line[:, None])[0])
            lines += 1
    return dict(active_hanger_lines=lines, **coverage(np.array(distances), 0.25))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "survey",
        "baseline_decoded",
        "candidate_decoded",
        "candidate_uncompressed",
    ):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            dict(
                north_tower=compare(
                    args.survey, args.baseline_decoded, args.candidate_decoded
                ),
                hangers=hangers(args.candidate_uncompressed),
            ),
            indent=2,
        )
    )
