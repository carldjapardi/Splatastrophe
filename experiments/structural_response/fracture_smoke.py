"""Check load-driven fracture within a solid and at an attachment in 2D."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def specimen():
    core = {(x, y) for x in range(4) for y in range(8)}
    attachment = {(x, y) for x in range(4, 6) for y in range(5, 8)}
    cells = sorted(core | attachment)
    positions = np.array(cells, dtype=float) * 0.25
    is_attachment = np.array([cell in attachment for cell in cells])
    fixed = positions[:, 1] == 0
    pairs = []
    for i, j in combinations(range(len(cells)), 2):
        dx = abs(cells[i][0] - cells[j][0])
        dy = abs(cells[i][1] - cells[j][1])
        if max(dx, dy) != 1:
            continue
        pairs.append((i, j))
    ends = np.array(pairs)
    start, end = ends.T
    interface = is_attachment[start] != is_attachment[end]
    rest_length = np.linalg.norm(positions[end] - positions[start], axis=1)
    stiffness = np.where(interface, 700, 1100)
    failure_strain = np.where(interface, 0.012, 0.032)
    return positions, fixed, is_attachment, ends, interface, rest_length, stiffness, failure_strain


def components(node_count, ends, intact, fixed, is_attachment):
    neighbors = [[] for _ in range(node_count)]
    for i, j in ends[intact]:
        neighbors[i].append(j)
        neighbors[j].append(i)
    remaining = set(range(node_count))
    groups = []
    while remaining:
        stack = [min(remaining)]
        group = []
        while stack:
            node = stack.pop()
            if node in remaining:
                remaining.remove(node)
                group.append(node)
                stack.extend(neighbors[node])
        groups.append({
            "nodes": sorted(int(node) for node in group),
            "anchored": bool(fixed[group].any()),
            "core_nodes": int((~is_attachment[group]).sum()),
            "attachment_nodes": int(is_attachment[group].sum()),
        })
    return groups


def simulate(input_amplitude, timestep):
    (rest, fixed, is_attachment, ends, interface,
     rest_length, stiffness, failure_strain) = specimen()
    start, end = ends.T
    pos = rest.copy()
    velocity = np.zeros_like(rest)
    intact = np.ones(len(ends), dtype=bool)
    breaks = []
    connectivity = []
    previous_groups = 1
    peak_displacement = 0.0
    for step in range(int(4 / timestep)):
        time = step * timestep
        ground_acceleration = input_amplitude * np.sin(np.pi * time / 4) ** 2
        ground_acceleration *= np.sin(2 * np.pi * 1.75 * time)
        delta = pos[end] - pos[start]
        length = np.linalg.norm(delta, axis=1)
        strain = (length - rest_length) / rest_length
        newly_broken = np.flatnonzero(intact & (strain > failure_strain))
        intact[newly_broken] = False
        for index in newly_broken:
            breaks.append({
                "time_s": round(time, 6),
                "nodes": ends[index].tolist(),
                "interface": bool(interface[index]),
                "tensile_strain": round(float(strain[index]), 6),
                "failure_strain": float(failure_strain[index]),
            })
        if newly_broken.size:
            groups = components(len(pos), ends, intact, fixed, is_attachment)
            if len(groups) != previous_groups:
                connectivity.append({"time_s": round(time, 6), "groups": groups})
                previous_groups = len(groups)
        force = delta * (stiffness * (length - rest_length) * intact
                         / np.maximum(length, 1e-12))[:, None]
        acceleration = -1.2 * velocity
        acceleration[:, 0] -= ground_acceleration
        np.add.at(acceleration, start, force)
        np.add.at(acceleration, end, -force)
        velocity[~fixed] += timestep * acceleration[~fixed]
        pos[~fixed] += timestep * velocity[~fixed]
        peak_displacement = max(peak_displacement, float(np.abs(pos[:, 0] - rest[:, 0]).max()))
    return {
        "input_amplitude_m_s2": input_amplitude,
        "maximum_relative_horizontal_displacement_m": peak_displacement,
        "interface_bonds_broken": sum(event["interface"] for event in breaks),
        "internal_bonds_broken": sum(not event["interface"] for event in breaks),
        "breaks": breaks,
        "connectivity_changes": connectivity,
        "final_groups": components(len(pos), ends, intact, fixed, is_attachment),
    }


def verify(cases):
    mild, strong, refined = (cases[name] for name in (
        "mild", "strong", "strong_half_timestep",
    ))
    if mild["breaks"] or len(mild["final_groups"]) != 1:
        raise RuntimeError("Mild shaking should leave the specimen intact")
    events = strong["connectivity_changes"]
    if len(events) != 2:
        raise RuntimeError("Expected attachment release followed by core fracture")
    attachment = next(group for group in events[0]["groups"] if not group["anchored"])
    fragments = [group for group in strong["final_groups"] if not group["anchored"]]
    if attachment["core_nodes"] or not attachment["attachment_nodes"]:
        raise RuntimeError("The first fragment should contain only the attachment")
    if len(fragments) != 2 or not any(group["core_nodes"] for group in fragments):
        raise RuntimeError("The second break should separate some of the core")
    if strong["final_groups"] != refined["final_groups"]:
        raise RuntimeError("The final fragment partition changes at the smaller timestep")
    refined_events = refined["connectivity_changes"]
    if len(events) != len(refined_events) or any(
        abs(a["time_s"] - b["time_s"]) > 0.002
        for a, b in zip(events, refined_events, strict=True)
    ):
        raise RuntimeError("Detachment times change by over 2 ms at the smaller timestep")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = {
        "mild": simulate(0.3, 0.001),
        "strong": simulate(8.0, 0.001),
        "strong_half_timestep": simulate(8.0, 0.0005),
    }
    verify(cases)
    record = {
        "model": "Illustrative 2D lattice of 1 kg point masses and axial springs",
        "lattice_spacing_m": 0.25,
        "input": "1.75 Hz horizontal base acceleration over 4 seconds with a sine-squared time envelope",
        "stiffness_n_m": {"within_solid": 1100, "at_attachment": 700},
        "failure_tensile_strain": {"within_solid": 0.032, "at_attachment": 0.012},
        "velocity_damping_per_s": 1.2,
        "limits": ["Synthetic dimensions and strengths", "Tensile bond failure only",
                   "No gravity, contact, debris rotation, or landmark prediction"],
        "timestep_s": {"mild": 0.001, "strong": 0.001, "strong_half_timestep": 0.0005},
        "cases": cases,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    for name, result in cases.items():
        groups = [(g["anchored"], g["core_nodes"], g["attachment_nodes"])
                  for g in result["final_groups"]]
        print(name, result["interface_bonds_broken"], result["internal_bonds_broken"], groups)


if __name__ == "__main__":
    main()
