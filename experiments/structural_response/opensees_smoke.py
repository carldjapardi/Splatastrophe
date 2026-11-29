"""Verify OpenSees relative displacement under an analytic base-excitation case."""
import json
import math

import openseespy.opensees as ops


def check_base_excitation():
    mass_kg = 2.0
    stiffness_n_per_m = 200.0
    amplitude_m_per_s2 = 1.5
    excitation_rad_s = 3.5
    step_s = .002
    steps = 1500

    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 0.0)
    ops.fix(1, 1)
    ops.mass(2, mass_kg)
    ops.uniaxialMaterial("Elastic", 1, stiffness_n_per_m)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)

    natural = math.sqrt(stiffness_n_per_m / mass_kg)
    measured_eigenvalue, = ops.eigen("-fullGenLapack", 1)
    assert math.isclose(math.sqrt(measured_eigenvalue), natural, rel_tol=1e-9)
    acceleration = [
        amplitude_m_per_s2 * math.sin(excitation_rad_s * step_s * i)
        for i in range(steps + 1)
    ]
    ops.timeSeries("Path", 1, "-dt", step_s, "-values", *acceleration, "-useLast")
    ops.pattern("UniformExcitation", 1, 1, "-accel", 1)

    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-11, 12)
    ops.algorithm("Newton")
    ops.integrator("Newmark", .5, .25)
    ops.analysis("Transient")
    relative_error = []
    reference_values = []
    for _ in range(steps):
        if ops.analyze(1, step_s) != 0:
            raise RuntimeError(f"Transient failed at {ops.getTime()}")
        time_s = ops.getTime()
        scale = -amplitude_m_per_s2 / (natural**2 - excitation_rad_s**2)
        reference = scale * (math.sin(excitation_rad_s*time_s)
                             - excitation_rad_s/natural*math.sin(natural*time_s))
        reference_values.append(reference)
        relative_error.append(ops.nodeDisp(2, 1) - reference)

    rmse_m = math.sqrt(sum(error**2 for error in relative_error)/len(relative_error))
    normalized = rmse_m / max(map(abs, reference_values))
    assert normalized < .001, normalized
    return {
        "engine": ops.version(),
        "case": "Synthetic undamped single-degree-of-freedom elastic oscillator using SI units",
        "steps": steps,
        "step_s": step_s,
        "mass_kg": mass_kg,
        "stiffness_n_per_m": stiffness_n_per_m,
        "excitation_rad_s": excitation_rad_s,
        "excitation_m_per_s2": amplitude_m_per_s2,
        "analytic_natural_period_s": 2*math.pi/natural,
        "solver_natural_period_s": 2*math.pi/math.sqrt(measured_eigenvalue),
        "displacement_rmse_m": rmse_m,
        "rmse_over_peak_reference": normalized,
    }


if __name__ == "__main__":
    print(json.dumps(check_base_excitation(), indent=2))
