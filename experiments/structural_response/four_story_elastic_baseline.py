"""Compare elastic roof motion and base shear with EPFL/EUCENTRE Test 1."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg, signal


def read_test(source):
    channels = ("Index", "Acc_ShakeTable", "DTOP", "Vb,ACC")
    with source.open(encoding="latin-1") as stream:
        names, units = next(stream).split(), next(stream).split()
        indices = [names.index(channel) for channel in channels]
        if [units[index] for index in indices] != ["-", "g", "mm", "kN"]:
            raise ValueError("Expected the published synchronized Test 1 channel units")
        rows = np.loadtxt(stream, usecols=indices)
    valid = rows[np.isfinite(rows).all(axis=1)]
    if len(valid) < 2 or not np.all(np.diff(valid[:, 0]) == 1):
        raise ValueError("Common finite samples must be contiguous")
    time = (valid[:, 0] - valid[0, 0]) / 1024.0
    return time, valid[:, 1] * 9.80665, valid[:, 2] * 0.001, valid[:, 3] * 1000


def compare(predicted, measured, scale):
    predicted_peak = float(np.abs(predicted).max())
    measured_peak = float(np.abs(measured).max())
    return {
        "root_mean_square_error": scale * float(np.sqrt(np.mean((predicted - measured)**2))),
        "peak_measured": scale * measured_peak,
        "peak_predicted": scale * predicted_peak,
        "correlation": float(np.corrcoef(predicted, measured)[0, 1]),
        "relative_peak_bias": (predicted_peak - measured_peak) / measured_peak,
    }


def run(source):
    time, ground_acceleration, measured_roof, measured_shear = read_test(source)
    # Pre-test period and floor masses from Tables 2 and 12 of Beyer et al.
    period = 0.13
    damping_ratio = 0.05
    floor_masses = np.array([17500.0, 17500.0, 17500.0, 16400.0])
    mass = np.diag(floor_masses)
    story_differences = np.eye(4) - np.eye(4, k=-1)
    unit_stiffness = story_differences.T @ story_differences
    unscaled_eigenvalues = linalg.eigvalsh(unit_stiffness, mass)
    story_stiffness = (2 * np.pi / period)**2 / unscaled_eigenvalues[0]
    stiffness = unit_stiffness * story_stiffness
    angular_frequencies = np.sqrt(linalg.eigvalsh(stiffness, mass))
    damping_modes = angular_frequencies[[0, -1]]
    alpha, beta = np.linalg.solve(
        np.column_stack((1 / damping_modes, damping_modes)), [2 * damping_ratio] * 2,
    )
    damping = alpha * mass + beta * stiffness
    system = np.block([
        [np.zeros((4, 4)), np.eye(4)],
        [-np.linalg.solve(mass, stiffness), -np.linalg.solve(mass, damping)],
    ])
    excitation = np.r_[np.zeros(4), -np.ones(4)].reshape(-1, 1)
    _, states, _ = signal.lsim(
        (system, excitation, np.eye(8), np.zeros((8, 1))),
        U=ground_acceleration, T=time,
    )
    displacement, velocity = states[:, :4], states[:, 4:]
    # The data define base shear as the sum of signed floor inertia forces.
    base_shear = (velocity @ damping.T + displacement @ stiffness.T).sum(axis=1)
    omega = angular_frequencies[0]
    _, single_roof, _ = signal.lsim(
        ([-1.0], [1.0, 2 * damping_ratio * omega, omega**2]),
        U=ground_acceleration, T=time,
    )
    return {
        "schema_version": 1,
        "dataset": "https://zenodo.org/records/11578",
        "data_file": "Conventional_Meas_Postprocessed_Test_1.txt",
        "data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "study": "https://doi.org/10.1007/s10518-015-9752-z",
        "test": 1,
        "sample_rate_hz": 1024,
        "common_finite_samples": len(time),
        "duration_s": float(time[-1]),
        "measured_ground_acceleration_peak_g": float(np.abs(ground_acceleration).max() / 9.80665),
        "input_channel": "Acc_ShakeTable",
        "response_channels": ["DTOP", "Vb,ACC"],
        "model": "Four equal-stiffness shear stories using published floor masses",
        "one_degree_baseline": "Unit-participation oscillator with the same first period and damping",
        "solver": "SciPy continuous-time linear system with piecewise-linear ground acceleration",
        "assumptions": {
            "floor_mass_kg": floor_masses.tolist(),
            "pretest_period_s": period,
            "story_stiffness_N_per_m": float(story_stiffness),
            "assumed_damping_ratio_lowest_and_highest_modes": damping_ratio,
            "rayleigh_coefficients_mass_then_stiffness": [float(alpha), float(beta)],
            "response_channels_used_to_fit": False,
        },
        "floor_mode_periods_s": (2 * np.pi / angular_frequencies).tolist(),
        "one_degree_roof_displacement_mm": compare(single_roof, measured_roof, 1000),
        "four_story_roof_displacement_mm": compare(displacement[:, 3], measured_roof, 1000),
        "four_story_base_shear_kN": compare(base_shear, measured_shear, 0.001),
        "limits": [
            "The exercise uses the mild calibration run and linear elastic models.",
            "The models do not simulate cracking, inelastic drift, or detached debris.",
            "Tests 8 and 9 remain reserved for nonlinear benchmark evaluation.",
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("synchronized_test_1", type=Path)
    cli.add_argument("output_json", type=Path)
    args = cli.parse_args()
    args.output_json.write_text(json.dumps(run(args.synchronized_test_1), indent=2) + "\n")
