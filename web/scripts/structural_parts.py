#!/usr/bin/env python3
"""Structural rigid-body decompositions for landmark earthquakes.

Pipeline (CPU only):
  1. PROPOSALS below are the engineering decomposition proposed by Grok Bot
     from orthographic renders of the decoded SOG means plus public sources
     (cited in each landmark's `sources`). Parts are named structural members
     with a role, a material, and a rationale.
  2. `fit_*` validates each proposal against the splats: horizontal extents are
     refit to splat percentiles, vertical split lines stay at the proposed
     course / floor lines, and the result is checked for overlap and voids.
  3. Joints are generated from shared faces; materials give Mohr-Coulomb beds
     (mortar: low tension, cohesion + friction) and ductile steel connections.
  4. `fill` generates interior Gaussians: solid parts are filled, hollow parts
     get wall shells plus floors and a stair, colored from nearby surface splats.
  5. After packing, `--assign` reads the packed SOG (PlayCanvas splat.index
     order) and writes one uint16 body id per splat (0 = static ground).

Usage:
  structural_parts.py build <landmark>      # layout JSON + interior PLY
  structural_parts.py assign <landmark>     # ids from the packed SOG
  structural_parts.py --report-only <landmark>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public" / "models"
sys.path.insert(0, str(Path(__file__).parent))
from remap_sand_castle_clump_ids import decode_sog_means  # noqa: E402

SH0 = 0.28209479177387814

# --------------------------------------------------------------------------
# Materials (SI). Strengths are plausible lower-bound values for historic
# construction; see the report for sources and assumptions.
MATERIALS = {
    "granite-cladding": dict(
        density=2700, ductile=False, tensile=0.10e6, cohesion=0.20e6, friction=0.70, compressive=100e6,
        note="Sierra granite ashlar facing set in lime-cement mortar with metal cramps. Mortar beds are weak in tension; stone carries compression and friction."),
    "cladding-tie": dict(
        density=2700, ductile=False, tensile=0.008e6, cohesion=0.010e6, friction=0.0, compressive=100e6,
        note="Cramps/anchors tying the facing back to the concrete-encased frame, smeared over the panel area. Fails first under out-of-plane inertia (spalling)."),
    "steel-frame": dict(
        density=7850, ductile=True, yield_=230e6, hinge_rotation=0.12,
        note="1914 riveted structural steel (~33 ksi yield) encased in concrete. Ductile: forms plastic hinges and bends before fracture."),
    "sandstone-masonry": dict(
        density=2150, ductile=False, tensile=0.15e6, cohesion=0.20e6, friction=0.65, compressive=35e6,
        note="Elbe sandstone blocks and column drums in lime mortar with iron dowels. Brittle: beds open in tension, then blocks rock and slide on friction."),
    "sandstone-lintel": dict(
        density=2150, ductile=False, tensile=0.10e6, cohesion=0.15e6, friction=0.60, compressive=35e6,
        note="Butt joints between architrave/frieze blocks over the columns, with iron cramps. Lintel joints open when a supporting column is lost."),
    "copper-sculpture": dict(
        density=8900, ductile=True, yield_=70e6, hinge_rotation=0.25,
        note="Hammered copper sheet on an iron armature, bolted to the attic. Ductile and light for its size."),
}

# --------------------------------------------------------------------------
# Landmark proposals.

SATHER_SOURCES = [
    "UC Berkeley Visitor Services, About the Campanile: 307 ft, steel frame encased in concrete and faced with granite, 500 tons of steel, ~12 million lb, braced on alternate levels for flexibility. https://visit.berkeley.edu/campus-attractions/campanile-sather-tower/history-campanile/about",
    "PCAD / Engineering News 1914-12-24 (Derleth): 303 ft above ground, base 33 ft square tapering to 30.5 ft at 189.5 ft, shaft to 224 ft then the crowning pyramid; 10 floors, stairs throughout, elevator to 7th floor; 16 columns on a grillage foundation; only the 4 corner columns continue above the 8th floor to the 10th, where trusses carry the pyramid; bracing in alternate bents only. https://pcad.lib.washington.edu/building/1687/",
    "UC Berkeley timeline / 2004 press release: 61-bell carillon above the 200-ft observation platform, bells 19 lb to 10,500 lb. https://visit.berkeley.edu/campus-attractions/campanile-sather-tower/history-campanile/history-timeline",
]
GATE_SOURCES = [
    "Brandenburg Gate (Langhans, 1788-91): sandstone, ~26 m tall, 65.5 m wide, 11 m deep; 12 Doric columns (6 per facade) forming 5 passages, central passage ~5.65 m; transverse walls between the column rows; Quadriga by Schadow (copper), restored 1958. https://en.wikipedia.org/wiki/Brandenburg_Gate",
    "Yushan's PR #39 (codex/task2-part-decomposition): 13 hand-fitted cuboids (6 column groups, 6 roof sections, sculpture), contact pairs and ground anchors on brandenburg-spirula.sog.",
]

def _sather_proposal():
    seg = [0.0, 0.11, 0.22, 0.33, 0.44, 0.545, 0.645]
    return dict(
        id="sather-tower", asset="sather-tower-surface-16a76405df80.sog", metersPerUnit=92.4,
        period_s=1.3, elf_k=1.4, spectral_g=0.55,
        sources=SATHER_SOURCES,
        summary=("Steel-frame tower (16 columns, braced on alternate levels) encased in concrete and faced with granite. "
                 "Hollow square shaft with 10 floors, stair and elevator; belfry carried by only the 4 corner columns; "
                 "heavy bells at ~200 ft; a hollow marble-faced pyramid on trusses. Load path: spire -> crown truss -> 4 corner piers -> "
                 "top core -> core courses -> grillage foundation. Cladding carries only its own weight down its beds and is tied back to the core."),
        shaft_segments=seg, cladding_m=0.75,
        belfry=(0.645, 0.725), crown=(0.725, 0.78), spire=(0.78, 0.885, 1.0),
    )

def _gate_proposal():
    return dict(
        id="brandenburg-gate", asset="brandenburg-gate-surface-35b57e695cb0.sog", metersPerUnit=1.0,
        period_s=0.2, elf_k=1.0, spectral_g=0.85,
        sources=GATE_SOURCES,
        summary=("Unreinforced sandstone portal: 6 column groups (front Doric column + back column + transverse wall), "
                 "entablature lintels spanning the 5 passages, a stepped attic and the copper Quadriga on the central attic. "
                 "Load path: Quadriga -> central attic -> entablature lintels -> column drums -> plinth. Side guardhouse porticos are "
                 "separate light colonnades. Mortar beds carry no meaningful tension, so failure is rocking/sliding of drums and lintels dropping out of the spans."),
        group_x=[(-21.5, -18.8), (-15.6, -13.3), (-9.6, -7.8), (-2.1, -0.3), (3.4, 5.7), (9.0, 12.2)],
        front_y=(-30.3, -27.3), back_y=(-21.9, -18.6),
        col_z=(0.0, 6.7, 13.4), ent_z=(13.4, 17.5), attic_z=(17.5, 20.6), plinth_z=(20.6, 21.6), quad_z=(21.6, 27.7),
        lintel_x=[-21.6, -14.45, -8.7, -1.2, 4.55, 12.3],
        attic_x=[-21.6, -8.9, -0.4, 12.3],
        portico_cols={"west": [-36.1, -33.0, -30.1, -27.4, -24.5], "east": [15.5, 18.3, 21.3, 24.0, 26.8]},
        portico_x={"west": (-37.0, -22.3), "east": (12.9, 28.3)}, portico_z=(0.0, 9.0, 10.9),
    )

# --------------------------------------------------------------------------

def load_ply(path):
    sys.path.insert(0, "/workspace/structural-parts/src")
    from plyio import read_ply
    return read_ply(path)


def box(name, role, material, lo, hi, rationale, **extra):
    lo = [float(v) for v in lo]; hi = [float(v) for v in hi]
    assert all(h > l for l, h in zip(lo, hi)), (name, lo, hi)
    return dict(id=name, role=role, material=material, min=lo, max=hi, rationale=rationale, **extra)


def fit_sather(P):
    pr = _sather_proposal()
    mpu = pr["metersPerUnit"]
    t = pr["cladding_m"] / mpu
    parts = []
    ax = np.abs(P[:, :2]).max(1)
    def hw(z0, z1):
        m = (P[:, 2] >= z0) & (P[:, 2] < z1)
        return float(np.percentile(ax[m], 99.5))
    seg = pr["shaft_segments"]
    floors_per = [2, 2, 2, 2, 1, 1]
    for i in range(len(seg) - 1):
        z0, z1 = seg[i], seg[i + 1]
        h = hw(z0 + (0.06 if i == 0 else 0.0), z1)  # ignore the plinth flare for the panels
        hb = max(h, hw(z0, z1)) if i == 0 else h
        core = h - t
        n = i + 1
        parts.append(box(f"core-{n}", "core", "steel-frame", [-core, -core, z0], [core, core, z1],
            f"Concrete-encased steel frame course {n} (floor diaphragms at the splice line). Hollow: walls, {floors_per[i]} floor(s), stair and elevator shaft. "
            "Carries all gravity load above and the overturning moment; ductile, so it hinges rather than snapping.",
            hollow=dict(wall_m=0.9, floors=floors_per[i], stair=True)))
        parts.append(box(f"clad-{n}-e", "cladding", "granite-cladding", [core, -hb, z0], [hb, hb, z1],
            "East granite facing (incl. corners). Self-weight goes down its own mortar beds; tied back to the core by cramps. Spalls when out-of-plane inertia beats the ties."))
        parts.append(box(f"clad-{n}-w", "cladding", "granite-cladding", [-hb, -hb, z0], [-core, hb, z1],
            "West granite facing (incl. corners)."))
        parts.append(box(f"clad-{n}-n", "cladding", "granite-cladding", [-core, core, z0], [core, hb, z1],
            "North granite facing between the corner stones."))
        parts.append(box(f"clad-{n}-s", "cladding", "granite-cladding", [-core, -hb, z0], [core, -core, z1],
            "South granite facing between the corner stones."))
    b0, b1 = pr["belfry"]
    hbf = hw(b0, b1 - 0.02)
    pier = 2.3 / mpu
    for name, sx, sy in [("ne", 1, 1), ("nw", -1, 1), ("se", 1, -1), ("sw", -1, -1)]:
        lo = [hbf - pier if sx > 0 else -hbf, hbf - pier if sy > 0 else -hbf, b0]
        hi = [hbf if sx > 0 else -hbf + pier, hbf if sy > 0 else -hbf + pier, b1]
        parts.append(box(f"belfry-pier-{name}", "pier", "steel-frame", lo, hi,
            "Belfry corner pier: one of the only 4 columns continuing above the 8th floor, granite-faced. The arched openings between piers make this a soft story; the piers carry the crown and spire and are the most likely plastic-hinge location.",
            fill_solid=True))
    screen = 0.75 / mpu
    for name, axis, sgn in [("e", 0, 1), ("w", 0, -1), ("n", 1, 1), ("s", 1, -1)]:
        lo = [0.0, 0.0, b0]; hi = [0.0, 0.0, b1]
        o = 1 - axis
        lo[o], hi[o] = -hbf + pier, hbf - pier
        lo[axis], hi[axis] = (hbf - screen, hbf) if sgn > 0 else (-hbf, -hbf + screen)
        parts.append(box(f"belfry-arcade-{name}", "arcade", "granite-cladding", lo, hi,
            "Arched screen between two belfry piers (three tall arches with balustrade). Mostly void, so it adds little stiffness: a light, brittle infill that sheds first when the piers rack.",
            fill_solid=True))
    bell = hbf - pier - 0.3 / mpu
    parts.append(box("bells", "mass", "steel-frame", [-bell, -bell, b0], [bell, bell, b0 + 0.045],
        "61-bell carillon (19 lb to 10,500 lb bronze) in its steel frame, sitting on the belfry floor. Concentrated mass high on the tower: it drives the overturning moment and the belfry shear.",
        mass_kg=60000.0, bells=True))
    c0, c1 = pr["crown"]
    hc = hw(c0, c1)
    parts.append(box("crown", "ring", "steel-frame", [-hc, -hc, c0], [hc, hc, c1],
        "Cornice and 10th-floor truss level that picks up the pyramid and spreads it to the 4 corner piers. Heavy stone ring.",
        hollow=dict(wall_m=1.6, floors=1, stair=False)))
    s0, s1, s2 = pr["spire"]
    for name, z0, z1 in [("spire-lower", s0, s1), ("spire-upper", s1, s2)]:
        h = hw(z0, min(z0 + 0.01, z1))
        parts.append(box(name, "spire", "steel-frame", [-h, -h, z0], [h, h, z1],
            "Hollow pyramid: marble facing on a light steel truss. Slender, top of the load path, high ELF acceleration; topples once the crown or piers hinge.",
            hollow=dict(wall_m=0.6, floors=0, stair=False), pyramid=True))
    masses = sather_masses(parts, mpu)
    for p in parts:
        p["mass_kg"] = masses[p["id"]]
    return pr, parts


def sather_masses(parts, mpu):
    """Distribute the documented ~5,440 t (12 million lb) over the parts."""
    out = {}
    for p in parts:
        lo, hi = np.array(p["min"]) * mpu, np.array(p["max"]) * mpu
        dims = hi - lo
        if p["role"] == "cladding":
            vol = dims.prod()
            out[p["id"]] = 2700 * vol * 0.85  # ashlar with mortar beds and some backing voids
        elif p["role"] == "core":
            # steel (~75 t per course), concrete encasement/backing wall, floors and stair
            wall = 0.9; per = 4 * (dims[0] - wall) * wall * dims[2]
            floors = p["hollow"]["floors"] * (dims[0] - 2 * wall) ** 2 * 0.2
            out[p["id"]] = 2300 * (per + floors) + 75000
        elif p["id"] == "bells":
            out[p["id"]] = p["mass_kg"]
        elif p["role"] == "arcade":
            out[p["id"]] = 2700 * dims.prod() * 0.3
        elif p["role"] == "pier":
            out[p["id"]] = 2500 * dims.prod() * 0.8
        elif p["role"] == "ring":
            out[p["id"]] = 2500 * (dims.prod() - (dims[0] - 2.0) ** 2 * dims[2]) + 40000
        elif p["role"] == "spire":
            # pyramid shell: lateral area * 0.6 m marble/concrete + truss
            base = dims[0]; out[p["id"]] = 2600 * 0.6 * 2 * base * math.hypot(base / 2, dims[2]) * 0.75 + 15000
    total = sum(out.values())
    target = 5.44e6
    # scale cladding + core (the bulk) so the total matches the documented weight
    bulk = sum(v for k, v in out.items() if k.startswith(("core", "clad")))
    s = (target - (total - bulk)) / bulk
    for k in out:
        if k.startswith(("core", "clad")):
            out[k] *= s
    return {k: float(v) for k, v in out.items()}


def fit_gate(P):
    pr = _gate_proposal()
    parts = []
    def fit_xy(lo, hi, z0, z1, pad=0.4, q=(0.5, 99.5)):
        m = (P[:, 0] > lo[0] - pad) & (P[:, 0] < hi[0] + pad) & (P[:, 1] > lo[1] - pad) & (P[:, 1] < hi[1] + pad) & (P[:, 2] >= z0) & (P[:, 2] < z1)
        if m.sum() < 50:
            return list(lo), list(hi), int(m.sum())
        a = np.percentile(P[m, :2], q[0], axis=0); b = np.percentile(P[m, :2], q[1], axis=0)
        return [float(a[0]), float(a[1])], [float(b[0]), float(b[1])], int(m.sum())
    c0, cm, c1 = pr["col_z"]
    fy, by = pr["front_y"], pr["back_y"]
    for g, (x0, x1) in enumerate(pr["group_x"]):
        n = g + 1
        for row, (y0, y1) in [("front", fy), ("back", by)]:
            # fit footprint on the shaft band (above the base, below the capital)
            lo, hi, _ = fit_xy([x0, y0], [x1, y1], 2.0, 12.0, pad=0.2, q=(1, 99))
            for lvl, z0, z1 in [("lower", c0, cm), ("upper", cm, c1)]:
                parts.append(box(f"col-{n}-{row}-{lvl}", "column", "sandstone-masonry", [lo[0], lo[1], z0], [hi[0], hi[1], z1],
                    ("End pier" if g in (0, 5) else "Doric column") + f" {n}, {row} row, {lvl} drums. Compression member; mortar beds between drums carry almost no tension, "
                    "so lateral load is resisted by self-weight (rocking) and bed friction. Slender drums are the first to rock.", solid_fraction=0.785 if g not in (0, 5) else 0.95))
        # transverse wall between the rows: fit x in the mid-depth band
        fl = [p for p in parts if p["id"] == f"col-{n}-front-lower"][0]; bl = [p for p in parts if p["id"] == f"col-{n}-back-lower"][0]
        lo = [max(fl["min"][0], bl["min"][0]) + 0.05, 0]; hi = [min(fl["max"][0], bl["max"][0]) - 0.05, 0]
        f_hi = [p for p in parts if p["id"] == f"col-{n}-front-lower"][0]["max"][1]
        b_lo = [p for p in parts if p["id"] == f"col-{n}-back-lower"][0]["min"][1]
        for lvl, z0, z1 in [("lower", c0, cm), ("upper", cm, c1)]:
            parts.append(box(f"wall-{n}-{lvl}", "wall", "sandstone-masonry", [lo[0], f_hi, z0], [hi[0], b_lo, z1],
                f"Transverse wall {n} ({lvl}) between front and back columns. Stiff in its own plane (front-back), it braces the column pair; out of plane it is a thin masonry wall.",
                solid_fraction=0.95))
    e0, e1 = pr["ent_z"]
    lx = pr["lintel_x"]
    ylo = min(fy[0], parts[0]["min"][1]); yhi = max(by[1], parts[2]["max"][1])
    for i in range(len(lx) - 1):
        _, _, n = fit_xy([lx[i], ylo], [lx[i + 1], yhi], e0, e1)
        span = "central" if i == 2 else "side"
        parts.append(box(f"lintel-{i + 1}", "lintel", "sandstone-masonry", [lx[i], ylo, e0], [lx[i + 1], yhi, e1],
            f"Entablature (architrave, triglyph frieze and cornice) over the {span} passage {i + 1}, butt-jointed over the column axes. Spans in flexure; drops out if a supporting column group rocks away.",
            solid_fraction=0.9))
    a0, a1 = pr["attic_z"]; ax_ = pr["attic_x"]
    for i, name in enumerate(["attic-west", "attic-center", "attic-east"]):
        lo, hi, _ = fit_xy([ax_[i], ylo], [ax_[i + 1], yhi], a0, a1, pad=0.0, q=(0.5, 99.5))
        parts.append(box(name, "attic", "sandstone-masonry", [ax_[i], max(ylo, lo[1]), a0], [ax_[i + 1], min(yhi, hi[1]), a1],
            "Stepped attic storey with relief panels. Heavy, high mass resting on the entablature; adds overturning demand to the columns.",
            solid_fraction=0.75))
    p0, p1 = pr["plinth_z"]
    lo, hi, _ = fit_xy([-8.9, ylo], [-0.4, yhi], p0, p1, pad=0.0)
    parts.append(box("quadriga-plinth", "attic", "sandstone-masonry", [lo[0], lo[1], p0], [hi[0], hi[1], p1],
        "Raised central attic step that carries the Quadriga.", solid_fraction=0.9))
    q0, q1 = pr["quad_z"]
    lo, hi, _ = fit_xy([-8.9, ylo], [-0.4, yhi], q0, q1, pad=0.0, q=(0.3, 99.7))
    parts.append(box("quadriga", "sculpture", "copper-sculpture", [lo[0], lo[1], q0], [hi[0], hi[1], q1],
        "Schadow's Quadriga: hollow hammered copper on an iron armature, bolted down. Light for its size but at the very top, so its anchors see the largest accelerations; ductile anchors bend before letting go.",
        mass_kg=12000.0, hollow=dict(wall_m=0.25, floors=0, stair=False)))
    # porticos
    pz0, pz1, pz2 = pr["portico_z"]
    for side, xs in pr["portico_cols"].items():
        px0, px1 = pr["portico_x"][side]
        for j, x in enumerate(xs):
            for row, (y0, y1) in [("front", (-30.6, -28.4)), ("back", (-20.2, -17.6))]:
                lo, hi, n = fit_xy([x - 0.6, y0], [x + 0.6, y1], 1.0, 8.5, pad=0.0, q=(1, 99))
                parts.append(box(f"portico-{side}-{j + 1}-{row}", "column", "sandstone-masonry", [lo[0], lo[1], pz0], [hi[0], hi[1], pz1],
                    f"Guardhouse portico column ({side}, {row} row). Slender monolith; rocks and topples on its base bed.", solid_fraction=0.785))
        gx = (px0, px0 + 3.0) if side == "west" else (px1 - 3.0, px1)
        glo, ghi, _ = fit_xy([gx[0], -26.6], [gx[1], -21.2], 0.5, 8.5, pad=0.0, q=(0.5, 99.5))
        parts.append(box(f"portico-{side}-guardhouse", "wall", "sandstone-masonry", [glo[0], glo[1], pz0], [ghi[0], ghi[1], pz1],
            f"Guardhouse end wall block ({side}) between the portico column rows. Squat masonry, braces the portico roof against sway.", solid_fraction=0.9))
        mid = 0.5 * (px0 + px1)
        lo, hi, _ = fit_xy([px0, -30.6], [px1, -17.6], pz1, pz2, pad=0.0)
        for k, (a, b) in enumerate([(px0, mid), (mid, px1)]):
            parts.append(box(f"portico-{side}-roof-{k + 1}", "lintel", "sandstone-lintel", [a, lo[1], pz1], [b, hi[1], pz2],
                "Portico entablature and flat roof. Light spans on slender columns; slides off when columns rock.", solid_fraction=0.55))
    for p in parts:
        if "mass_kg" in p:
            continue
        dims = np.array(p["max"]) - np.array(p["min"])
        p["mass_kg"] = float(MATERIALS[p["material"]]["density"] * dims.prod() * p.get("solid_fraction", 1.0))
    return pr, parts

# --------------------------------------------------------------------------
# Validation and joints.

def overlaps(parts, tol):
    bad = []
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            ov = [min(a["max"][k], b["max"][k]) - max(a["min"][k], b["min"][k]) for k in range(3)]
            if all(o > tol for o in ov):
                bad.append((a["id"], b["id"], float(np.prod(ov))))
    return bad


def make_joints(parts, tol, ground_z, min_overlap=0.0):
    joints = []
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            for k in range(3):
                for lower, upper in ((a, b), (b, a)):
                    if abs(upper["min"][k] - lower["max"][k]) > tol:
                        continue
                    o = [k2 for k2 in range(3) if k2 != k]
                    ov = [min(a["max"][j], b["max"][j]) - max(a["min"][j], b["min"][j]) for j in o]
                    if min(ov) <= max(tol, min_overlap):
                        continue
                    c = [0.0, 0.0, 0.0]
                    c[k] = 0.5 * (upper["min"][k] + lower["max"][k])
                    for j in o:
                        c[j] = 0.5 * (max(a["min"][j], b["min"][j]) + min(a["max"][j], b["max"][j]))
                    dims = [0.0, 0.0, 0.0]
                    for j, v in zip(o, ov):
                        dims[j] = v
                    joints.append(dict(lower=lower["id"], upper=upper["id"], axis=k, center=c, dims=dims))
    for p in parts:
        if p["min"][2] <= ground_z + tol:
            c = [0.5 * (p["min"][0] + p["max"][0]), 0.5 * (p["min"][1] + p["max"][1]), p["min"][2]]
            joints.append(dict(lower="__ground__", upper=p["id"], axis=2, center=c,
                               dims=[p["max"][0] - p["min"][0], p["max"][1] - p["min"][1], 0.0]))
    return joints


def joint_material(j, byid):
    up = byid[j["upper"]]; lo = byid.get(j["lower"])
    roles = {up["role"], lo["role"] if lo else "ground"}
    mats = {up["material"], lo["material"] if lo else None}
    if "arcade" in roles and "bells" not in (up["id"], lo["id"] if lo else ""):
        return ("bed" if j["axis"] == 2 else "head"), "granite-cladding"
    if j["axis"] != 2 and "cladding" in roles and ("core" in roles):
        return "tie", "cladding-tie"
    if "cladding" in roles:
        return ("bed" if j["axis"] == 2 else "head"), "granite-cladding"
    if "copper-sculpture" in mats:
        return "bed", "copper-sculpture"
    if "steel-frame" in mats:
        return ("bed" if j["axis"] == 2 else "head"), "steel-frame"
    if j["axis"] == 2:
        return "bed", "sandstone-masonry"
    return "head", "sandstone-lintel"


def section_for(j, kind, mat, byid, landmark, mpu):
    """Real-unit section properties for the joint check."""
    dims = [d * mpu for d in j["dims"]]
    o = [k for k in range(3) if k != j["axis"]]
    b, d = dims[o[0]], dims[o[1]]
    sec = dict(area=b * d, b=b, d=d)
    up = byid[j["upper"]]; lo = byid.get(j["lower"])
    if MATERIALS[mat]["ductile"]:
        if up["role"] in ("core",) or (lo and lo["role"] == "core" and up["role"] in ("core",)):
            # Transformed composite section: 16 perimeter columns (~1.0 m^2 of steel at the
            # base) plus the concrete encasement / granite backing in compression, expressed
            # as equivalent steel area; tapers with the column schedule.
            z = j["center"][2]
            As = 1.6 - 0.9 * min(1.0, z / 0.645)
            sec.update(steel_area=As, steel_depth=d - 1.0)
        elif up["role"] == "pier" or (lo and lo["role"] == "pier"):
            sec.update(steel_area=0.12, steel_depth=1.6)  # heavy built-up corner column + encasement
        elif up["role"] in ("ring",):
            sec.update(steel_area=0.12, steel_depth=1.6)
        elif up["role"] == "spire":
            sec.update(steel_area=0.07, steel_depth=0.7 * d)  # four truss chords anchored into the crown
        elif up["role"] == "mass":
            sec.update(steel_area=0.06, steel_depth=0.6 * d)
        elif up["role"] == "sculpture":
            sec.update(steel_area=0.012, steel_depth=0.5 * min(b, d))
        else:
            sec.update(steel_area=0.05, steel_depth=0.5 * d)
    return sec


def build_layout_sather_v2():
    import sather_tower_v2 as v2
    pr = v2.proposal()
    d = load_ply("/workspace/structural-parts/work/sather.ply")
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    parts = v2.fit(P)
    mpu = pr["metersPerUnit"]
    tol = 1e-4
    bad = overlaps(parts, tol)
    byid = {p["id"]: p for p in parts}
    joints = []
    for j in make_joints(parts, tol, 0.0, min_overlap=0.2 / mpu):
        kind, mat = v2.joint_material(j, byid)
        dims = [v * mpu for v in j["dims"]]
        o = [k for k in range(3) if k != j["axis"]]
        up = byid[j["upper"]]; lo = byid.get(j["lower"])
        ext = lambda p: (p["max"][j["axis"]] - p["min"][j["axis"]]) * mpu
        gauge = 0.5 * ext(up) + (0.5 * ext(lo) if lo else 0.5 * ext(up))
        joints.append(dict(id=f"{j['lower']}|{j['upper']}", bodyA=j["upper"], bodyB=j["lower"], kind=kind, material=mat,
                           axis=j["axis"], center=[float(v) for v in j["center"]], area=float(dims[o[0]] * dims[o[1]]),
                           b=float(dims[o[0]]), d=float(dims[o[1]]), gauge_m=float(gauge), weak=bool(v2.is_weak(j))))
    layout = dict(schemaVersion=2, id=pr["id"], model="bonded-tower", asset=f"models/{pr['asset']}", metersPerUnit=mpu,
                  frame="SOG model frame (rotationX 0, z up). The runtime subtracts the motion base.",
                  method="Grok Bot structural decomposition from SOG renders + cited sources, refit to splat percentiles; bond laws ported from the offline 303k-body DEM study. See scripts/sather_tower_v2.py.",
                  summary=pr["summary"], sources=pr["sources"],
                  seismic=dict(period_s=pr["period_s"], elf_k=pr["elf_k"], spectral_g=pr["spectral_g"],
                               note="Bonded-tower model: the standing tower is a fiber-section chain driven by the ground acceleration; these ELF values are informative only."),
                  bondLaws=dict(E=v2.E_SOFT, weakFactor=v2.WEAK_FACTOR, weakCourses=v2.WEAK_Z,
                                note="Strains are measured from the gravity-settled state (pre-settle zeroes them), as in the DEM."),
                  materials={k: dict(v) for k, v in v2.LAWS.items()},
                  parts=parts, joints=joints, overlaps=bad)
    return layout, P, d


def build_layout(name):
    if name == "sather-tower":
        return build_layout_sather_v2()
    pr_fn, fit = {"sather-tower": (_sather_proposal, fit_sather), "brandenburg-gate": (_gate_proposal, fit_gate)}[name]
    pr = pr_fn()
    d = load_ply(f"/workspace/structural-parts/work/{'sather' if name == 'sather-tower' else 'gate'}.ply")
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    pr, parts = fit(P)
    mpu = pr["metersPerUnit"]
    tol = 1e-4 * (1 if mpu > 10 else 50)
    bad = overlaps(parts, tol)
    byid = {p["id"]: p for p in parts}
    ground_z = 0.0
    joints = []
    for j in make_joints(parts, tol, ground_z, min_overlap=0.2 / mpu):
        kind, mat = joint_material(j, byid)
        if j["lower"] == "__ground__":
            kind = "ground"
        sec = section_for(j, kind, mat, byid, name, mpu)
        joints.append(dict(id=f"{j['lower']}|{j['upper']}", bodyA=j["upper"], bodyB=j["lower"], kind=kind, material=mat,
                           axis=j["axis"], center=[float(v) for v in j["center"]], **{k: float(v) for k, v in sec.items()}))
    # Box surface splats: bodies with splats on their faces get validated for coverage.
    layout = dict(schemaVersion=1, id=pr["id"], asset=f"models/{pr['asset']}", metersPerUnit=mpu,
                  frame="SOG model frame (rotationX 0, z up). The runtime subtracts the motion base.",
                  method="Grok Bot structural proposal from SOG renders + cited sources, refit to splat percentiles; see scripts/structural_parts.py.",
                  summary=pr["summary"], sources=pr["sources"],
                  seismic=dict(period_s=pr["period_s"], elf_k=pr["elf_k"], spectral_g=pr["spectral_g"],
                               note="Equivalent-lateral-force demand: base shear coefficient spectral_g at the M6.5 reference, distributed by m*z^k, timed by the proxy oscillator."),
                  materials={k: {kk: vv for kk, vv in v.items()} for k, v in MATERIALS.items()},
                  parts=parts, joints=joints, overlaps=bad)
    return layout, P, d


if __name__ == "__main__" and sys.argv[1] == "proposal":
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == "proposal":
        layout, P, _ = build_layout(name)
        print(json.dumps(dict(parts=len(layout["parts"]), joints=len(layout["joints"]), overlaps=layout["overlaps"][:10],
                              mass_t=round(sum(p["mass_kg"] for p in layout["parts"]) / 1000, 1)), indent=1))
        for p in layout["parts"]:
            print(f"{p['id']:28s} {p['role']:9s} min {np.round(p['min'],3)} max {np.round(p['max'],3)} {p['mass_kg']/1000:8.1f} t")
        from collections import Counter
        print(Counter((j['kind'], j['material']) for j in layout['joints']))

# --------------------------------------------------------------------------
# Interior Gaussians.

def _voxelize(P, C, lo, s, shape):
    ijk = np.floor((P - lo) / s).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < np.array(shape)), 1)
    ijk = ijk[ok]
    flat = np.ravel_multi_index(ijk.T, shape)
    occ = np.zeros(int(np.prod(shape)), bool); occ[flat] = True
    csum = np.zeros((int(np.prod(shape)), 3)); cnt = np.zeros(int(np.prod(shape)))
    np.add.at(csum, flat, C[ok]); np.add.at(cnt, flat, 1)
    col = np.where(cnt[:, None] > 0, csum / np.maximum(cnt, 1)[:, None], np.nan)
    return occ.reshape(shape), col.reshape(shape + (3,))


def _hull_inside(occ):
    inside = np.ones_like(occ)
    for ax in (0, 1):
        f = np.maximum.accumulate(occ, axis=ax)
        b = np.flip(np.maximum.accumulate(np.flip(occ, ax), axis=ax), ax)
        inside &= f & b
    return inside & ~occ


def _dilate(m, steps):
    out = m.copy()
    for _ in range(steps):
        n = out.copy()
        for ax in range(3):
            n[tuple(slice(1, None) if a == ax else slice(None) for a in range(3))] |= out[tuple(slice(None, -1) if a == ax else slice(None) for a in range(3))]
            n[tuple(slice(None, -1) if a == ax else slice(None) for a in range(3))] |= out[tuple(slice(1, None) if a == ax else slice(None) for a in range(3))]
        out = n
    return out


def _propagate_color(col, iters):
    have = ~np.isnan(col[..., 0])
    col = np.where(have[..., None], col, 0.0)
    for _ in range(iters):
        acc = np.zeros_like(col); cnt = np.zeros(have.shape)
        for ax in range(3):
            for sh in (1, -1):
                acc += np.roll(col * have[..., None], sh, axis=ax); cnt += np.roll(have, sh, axis=ax)
        new = (~have) & (cnt > 0)
        if not new.any():
            break
        col[new] = acc[new] / cnt[new][:, None]
        have = have | new
    return col


def fill_interior(layout, d, P):
    mpu = layout["metersPerUnit"]
    s_m = 0.35 if layout["id"] == "sather-tower" else 0.30
    s = s_m / mpu
    C = np.clip(0.5 + SH0 * np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], 1), 0, 1)
    A = 1 / (1 + np.exp(-d["opacity"]))
    keep = A > 0.3
    lo = P.min(0) - 2 * s
    shape = tuple(int(v) for v in np.ceil((P.max(0) + 2 * s - lo) / s))
    occ, col = _voxelize(P[keep], C[keep], lo, s, shape)
    inside = _hull_inside(occ)
    near = _dilate(occ, 1)
    col = _propagate_color(col, 60)
    rng = np.random.default_rng(7)
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    centers = lo + (grid + 0.5) * s
    pts, cols, owner = [], [], []
    def emit(mask_or_pts, part, color=None, tint=0.92):
        if isinstance(mask_or_pts, np.ndarray) and mask_or_pts.dtype == bool:
            q = centers[mask_or_pts]; c = col[mask_or_pts] * tint
        else:
            q = np.asarray(mask_or_pts); c = np.tile(np.asarray(color, float), (len(q), 1))
        if not len(q):
            return 0
        q = q + rng.uniform(-0.2, 0.2, q.shape) * s
        lo_b, hi_b = np.array(part["min"]) + 0.3 * s, np.array(part["max"]) - 0.3 * s
        q = np.clip(q, lo_b, hi_b)
        pts.append(q); cols.append(np.clip(c, 0, 1)); owner.append(np.full(len(q), part["id"]))
        return len(q)
    def in_box(part, inset=0.0):
        a = np.array(part["min"]) + inset; b = np.array(part["max"]) - inset
        return np.all((centers >= a) & (centers <= b), -1)
    # Facing profile: median half-width of the surface per z bin (towers only).
    axw = np.abs(P[:, :2]).max(1); zb = 0.002
    prof_idx = np.floor(P[:, 2] / zb).astype(int)
    prof = np.zeros(prof_idx.max() + 2)
    for i in np.unique(prof_idx):
        prof[i] = np.median(axw[prof_idx == i])
    def emit_facing(part):
        sc = 0.25 / mpu
        a = np.array(part["min"]); b = np.array(part["max"])
        g = np.stack(np.meshgrid(*[np.arange(a[k] + 0.5 * sc, b[k], sc) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
        lim = prof[np.clip(np.floor(g[:, 2] / zb).astype(int), 0, len(prof) - 1)] - 0.6 * sc
        ok = np.abs(g[:, :2]).max(1) <= lim
        if part["role"] == "arcade":
            ok &= (np.floor((g[:, 2] - a[2]) / (3 * sc)) % 3 == 0)  # screen is mostly open: keep a few courses
        q = g[ok]
        if not len(q):
            return 0
        ijk = np.clip(np.floor((q - lo) / s).astype(int), 0, np.array(shape) - 1)
        c = col[ijk[:, 0], ijk[:, 1], ijk[:, 2]] * 0.9
        pts.append(q + rng.uniform(-0.2, 0.2, q.shape) * sc); cols.append(np.clip(c, 0, 1)); owner.append(np.full(len(q), part["id"]))
        return len(q)
    def emit_prism(part, round_, color=None):
        sc = s
        inset = 0.18 / mpu
        a = np.array(part["min"]) + inset; b = np.array(part["max"]) - inset
        a[2] = part["min"][2] + 0.5 * sc; b[2] = part["max"][2] - 0.5 * sc
        g = np.stack(np.meshgrid(*[np.arange(a[k], b[k] + 1e-9, sc) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
        if round_:
            c0 = 0.5 * (a + b); r = 0.5 * (b - a)
            g = g[((g[:, 0] - c0[0]) / r[0]) ** 2 + ((g[:, 1] - c0[1]) / r[1]) ** 2 <= 1.0]
        if not len(g):
            return 0
        ijk = np.clip(np.floor((g - lo) / s).astype(int), 0, np.array(shape) - 1)
        c = col[ijk[:, 0], ijk[:, 1], ijk[:, 2]] * 0.92 if color is None else np.tile(np.asarray(color, float), (len(g), 1)) * rng.uniform(0.93, 1.05, (len(g), 1))
        pts.append(g + rng.uniform(-0.2, 0.2, g.shape) * sc); cols.append(np.clip(c, 0, 1)); owner.append(np.full(len(g), part["id"]))
        return len(g)
    stats = {}
    concrete = (0.60, 0.58, 0.54); steel = (0.30, 0.30, 0.32); bronze = (0.55, 0.40, 0.18)
    v2 = layout.get("model") == "bonded-tower"
    for part in layout["parts"]:
        role = part["role"]; n = 0
        if v2 and role in ("column", "girder"):
            n += emit_prism(part, round_=False, color=concrete)
        elif v2 and role == "pier":
            n += emit_prism(part, round_=False)
        elif v2 and role == "floor":
            n += emit(in_box(part, 0.25 * s), part, concrete)
        elif v2 and role == "stair":
            # light shaft wall around the elevator plus switchback steel flights rising through the story
            a = np.array(part["min"]); b = np.array(part["max"])
            m = in_box(part, 0.3 * s)
            r = np.maximum(np.abs(centers[..., 0] - 0.5 * (a[0] + b[0])), np.abs(centers[..., 1] - 0.5 * (a[1] + b[1])))
            half = 0.5 * (b[0] - a[0])
            n += emit(m & (r >= half - 1.3 * s), part, concrete)
            h = b[2] - a[2]; flights = 4
            fz = (centers[..., 2] - a[2]) / h * flights
            k = np.floor(fz); frac = fz - k
            run = a[1] + 0.2 * (b[1] - a[1]) + frac * 0.6 * (b[1] - a[1])
            xs = np.where(k % 2 == 0, 0.25, -0.25) * (b[0] - a[0]) + 0.5 * (a[0] + b[0])
            on = (np.abs(centers[..., 1] - run) <= 0.8 * s) & (np.abs(centers[..., 0] - xs) <= 0.2 * (b[0] - a[0]))
            n += emit(m & on & (r < half - 1.3 * s), part, steel)
        elif v2 and role == "mass":
            a = np.array(part["min"]); b = np.array(part["max"])
            bells = []
            for fx, fy, rm in [(0.0, 0.0, 0.8), (0.55, 0.55, 0.35), (-0.55, 0.5, 0.3), (0.5, -0.6, 0.28)]:
                cx = 0.5 * (a[0] + b[0]) + fx * 0.5 * (b[0] - a[0]); cy = 0.5 * (a[1] + b[1]) + fy * 0.5 * (b[1] - a[1])
                rr = rm / mpu; top = a[2] + 0.75 * (b[2] - a[2])
                for tt in np.linspace(0, 1, 9):
                    rad = rr * (0.55 + 0.45 * tt); z = top - tt * 2.2 * rr
                    for ang in np.linspace(0, 2 * np.pi, max(8, int(2 * np.pi * rad / (0.5 * s))), endpoint=False):
                        bells.append((cx + rad * np.cos(ang), cy + rad * np.sin(ang), z))
            n += emit(np.array(bells), part, bronze)
            frame = in_box(part, 0.5 * s) & (np.abs(centers[..., 2] - (b[2] - s)) <= 0.5 * s)
            n += emit(frame, part, steel)
        elif v2 and role == "ring":
            n += emit_facing(part)
            if not n:
                n += emit(in_box(part) & inside & ~near, part)
        elif role == "core":
            # procedural hollow course: wall band, floors, elevator shaft and switchback stair
            a = np.array(part["min"]); b = np.array(part["max"])
            wall = part["hollow"]["wall_m"] / mpu
            m = in_box(part, 0.5 * s)
            edge = np.minimum(np.minimum(centers[..., 0] - a[0], b[0] - centers[..., 0]), np.minimum(centers[..., 1] - a[1], b[1] - centers[..., 1]))
            n += emit(m & (edge <= wall), part, concrete); n_wall = n
            nf = part["hollow"]["floors"]
            for k in range(nf):
                zf = a[2] + (k + 0.5) * (b[2] - a[2]) / nf
                n += emit(m & (np.abs(centers[..., 2] - zf) <= 0.6 * s), part, concrete)
            shaft = 1.4 / mpu
            ring = (np.maximum(np.abs(centers[..., 0]), np.abs(centers[..., 1])) <= shaft) & (np.maximum(np.abs(centers[..., 0]), np.abs(centers[..., 1])) > shaft - s)
            n += emit(m & ring, part, concrete)
            # stair: flights between the elevator shaft and the east/west walls, rising with z
            h = b[2] - a[2]; flights = max(2, 2 * nf)
            fz = (centers[..., 2] - a[2]) / h * flights
            k = np.floor(fz); frac = fz - k
            xs = np.where(k % 2 == 0, 1, -1)
            run = a[1] + 0.15 * (b[1] - a[1]) + frac * 0.7 * (b[1] - a[1])
            on = (np.abs(centers[..., 1] - run) <= 0.8 * s) & (np.abs(centers[..., 0] * xs - 0.5 * (shaft + b[0] - wall)) <= 0.25 * (b[0] - wall - shaft))
            n += emit(m & on, part, steel)
        elif role == "mass" and part.get("bells"):
            a = np.array(part["min"]); b = np.array(part["max"])
            bells = []
            for i, (fx, fy, r) in enumerate([(-0.5, -0.5, 1.1), (0.5, -0.5, 0.9), (-0.5, 0.5, 0.8), (0.5, 0.5, 0.7), (0, 0, 1.4), (0, -0.6, 0.5), (0, 0.6, 0.5), (-0.6, 0, 0.55), (0.6, 0, 0.6)]):
                cx = 0.5 * (a[0] + b[0]) + fx * 0.5 * (b[0] - a[0]); cy = 0.5 * (a[1] + b[1]) + fy * 0.5 * (b[1] - a[1])
                rr = r / mpu; top = a[2] + 0.7 * (b[2] - a[2])
                for t in np.linspace(0, 1, 9):
                    rad = rr * (0.55 + 0.45 * t); z = top - t * 2.2 * rr
                    for ang in np.linspace(0, 2 * np.pi, max(8, int(2 * np.pi * rad / (0.6 * s))), endpoint=False):
                        bells.append((cx + rad * np.cos(ang), cy + rad * np.sin(ang), z))
            n += emit(np.array(bells), part, bronze)
            frame = in_box(part, 0.5 * s) & ((np.abs(centers[..., 2] - (b[2] - s)) <= 0.5 * s) & ((np.abs(centers[..., 0] % (1.6 / mpu)) < s) | (np.abs(centers[..., 1] % (1.6 / mpu)) < s)))
            n += emit(frame, part, steel)
        elif role == "sculpture":
            n = 0  # hollow copper sheet: no interior by design
        elif "hollow" in part:
            wall = int(round(part["hollow"]["wall_m"] / s_m))
            m = in_box(part) & inside & ~near
            shell = m & _dilate(~(inside | occ), max(1, wall) + 2)  # within `wall` voxels of the outside
            n += emit(shell, part)
            if part["hollow"].get("floors"):
                a = np.array(part["min"]); b = np.array(part["max"])
                n += emit(m & (np.abs(centers[..., 2] - 0.5 * (a[2] + b[2])) <= 0.6 * s), part, concrete)
        else:
            if role in ("cladding", "arcade"):
                n += emit_facing(part)
            elif role in ("column", "wall"):
                n += emit_prism(part, round_=(role == "column" and not part["rationale"].startswith("End pier")))
            else:
                n += emit(in_box(part) & inside & ~near, part)
        stats[part["id"]] = int(n)
    Q = np.concatenate(pts); Cc = np.concatenate(cols); O = np.concatenate(owner)
    return Q, Cc, O, s, stats


def write_interior_ply(Q, Cc, s, path, template):
    sys.path.insert(0, "/workspace/structural-parts/src")
    from plyio import write_ply
    out = np.zeros(len(Q), dtype=template.dtype)
    out["x"], out["y"], out["z"] = Q[:, 0], Q[:, 1], Q[:, 2]
    out["rot_0"] = 1.0
    for k in ("rot_1", "rot_2", "rot_3"):
        out[k] = 0.0
    ls = math.log(0.55 * s)
    for k in ("scale_0", "scale_1", "scale_2"):
        out[k] = ls
    out["opacity"] = 3.0
    for i in range(3):
        out[f"f_dc_{i}"] = (Cc[:, i] - 0.5) / SH0
    write_ply(path, out)
    return out


# --------------------------------------------------------------------------
# Body ids in packed SOG order.

def assign_ids(points, parts, mpu, static_z_m=0.35, tol_m=1.5):
    """1-based part index per splat; 0 = static ground/pavement (moves with the ground only)."""
    lo = np.array([p["min"] for p in parts]); hi = np.array([p["max"] for p in parts])
    vol = np.prod(hi - lo, 1)
    best = np.full(len(points), -1); bestd = np.full(len(points), np.inf)
    many = len(parts) > 120
    if many:
        # Hundreds of members: score only the 48 boxes whose surfaces are nearest by center + half-diagonal.
        from scipy.spatial import cKDTree
        tree = cKDTree(0.5 * (lo + hi))
    step = 20_000 if many else 100_000
    for s0 in range(0, len(points), step):
        q = points[s0:s0 + step, None, :]
        if many:
            _, cand = tree.query(points[s0:s0 + step], k=min(48, len(parts)))
            L, H = lo[cand], hi[cand]
        else:
            cand = None; L, H = lo[None], hi[None]
        out = np.maximum(L - q, 0) + np.maximum(q - H, 0)
        dist = np.linalg.norm(out, axis=2)
        depth = np.minimum(q - L, H - q).min(2)  # >0 inside
        v = vol[cand] if many else vol[None]
        score = dist - 1e-6 * np.clip(depth, 0, None) / np.maximum(v, 1e-12) ** (1 / 3)
        k = score.argmin(1)
        r = np.arange(len(k))
        best[s0:s0 + len(k)] = cand[r, k] if many else k; bestd[s0:s0 + len(k)] = dist[r, k]
    ids = best + 1
    zmin = min(p["min"][2] for p in parts)
    static = ((points[:, 2] - zmin) * mpu < static_z_m) & (bestd > 0) | (bestd * mpu > tol_m)
    ids[static] = 0
    return ids.astype(np.uint16), bestd * mpu, static


def report(name, sog=None):
    lay = json.loads((PUBLIC / f"{name}-parts.json").read_text())
    sog = sog or PUBLIC / Path(lay["asset"]).name
    pts = decode_sog_means(sog)
    ids = np.fromfile(PUBLIC / f"{name}-part-ids.bin", dtype=np.uint16)
    recomputed, dist, static = assign_ids(pts, lay["parts"], lay["metersPerUnit"])
    mpu = lay["metersPerUnit"]
    lo = np.array([p["min"] for p in lay["parts"]]); hi = np.array([p["max"] for p in lay["parts"]])
    moving = ids > 0
    k = ids[moving].astype(int) - 1
    q = pts[moving]
    d = np.linalg.norm(np.maximum(lo[k] - q, 0) + np.maximum(q - hi[k], 0), axis=1) * mpu
    counts = np.bincount(ids, minlength=len(lay["parts"]) + 1)
    return dict(splatCount=int(len(pts)), idCount=int(len(ids)), partCount=len(lay["parts"]),
                matchesRecomputed=bool(np.array_equal(ids, recomputed)), staticSplats=int((ids == 0).sum()),
                emptyParts=[lay["parts"][i]["id"] for i in range(len(lay["parts"])) if counts[i + 1] == 0],
                maxDistanceM=float(d.max()) if len(d) else 0.0, p99DistanceM=float(np.percentile(d, 99)) if len(d) else 0.0,
                fractionInside=float((d <= 1e-6).mean()), fractionWithin05m=float((d <= 0.5).mean()), height=float(pts[:, 2].max() - pts[:, 2].min()),
                interiorSplats=lay.get("interior", {}).get("count", 0))


def main():
    cmd = sys.argv[1]
    if cmd == "--report-only":
        print(json.dumps(report(sys.argv[2])))
        return
    name = sys.argv[2]
    import os
    work = Path(os.environ.get("STRUCTURAL_WORK", "/workspace/structural-parts/work"))
    work.mkdir(parents=True, exist_ok=True)
    if cmd == "build":
        layout, P, d = build_layout(name)
        Q, Cc, O, s, stats = fill_interior(layout, d, P)
        write_interior_ply(Q, Cc, s, work / f"{name}-interior.ply", d)
        sys.path.insert(0, "/workspace/structural-parts/src")
        from plyio import write_ply, read_ply
        inter = read_ply(work / f"{name}-interior.ply")
        write_ply(work / f"{name}-combined.ply", np.concatenate([d, inter.astype(d.dtype)]))
        layout["interior"] = dict(count=int(len(Q)), spacing_m=round(s * layout["metersPerUnit"], 3), perPart=stats)
        (work / f"{name}-layout.json").write_text(json.dumps(layout, indent=1))
        print(json.dumps(dict(surface=int(len(P)), interior=int(len(Q)), perPart=stats)))
    elif cmd == "relayout":
        # Joints/materials changed but part boxes did not: keep ids and the SOG.
        old = json.loads((PUBLIC / f"{name}-parts.json").read_text())
        layout, _, _ = build_layout(name)
        assert [p["min"] for p in layout["parts"]] == [p["min"] for p in old["parts"]], "part boxes changed: rerun build/assign"
        assert [p["max"] for p in layout["parts"]] == [p["max"] for p in old["parts"]], "part boxes changed: rerun build/assign"
        layout.pop("overlaps", None)
        for key in ("asset", "interior", "meansAabb"):
            layout[key] = old[key]
        (PUBLIC / f"{name}-parts.json").write_text(json.dumps(layout, indent=1))
        print(len(layout["joints"]), "joints")
    elif cmd == "assign":
        sog = Path(sys.argv[3])
        layout = json.loads((work / f"{name}-layout.json").read_text())
        layout["asset"] = f"models/{sog.name}"
        pts = decode_sog_means(sog)
        ids, dist, static = assign_ids(pts, layout["parts"], layout["metersPerUnit"])
        ids.tofile(PUBLIC / f"{name}-part-ids.bin")
        layout.pop("overlaps", None)
        layout["meansAabb"] = [pts.min(0).round(6).tolist(), pts.max(0).round(6).tolist()]
        (PUBLIC / f"{name}-parts.json").write_text(json.dumps(layout, indent=1))
        counts = np.bincount(ids, minlength=len(layout["parts"]) + 1)
        print(json.dumps(dict(splats=int(len(pts)), static=int(counts[0]), minPerPart=int(counts[1:].min()),
                              p99m=float(np.percentile(dist[ids > 0], 99)), maxm=float(dist[ids > 0].max()))))


if __name__ == "__main__" and sys.argv[1] in ("build", "assign", "relayout", "--report-only"):
    main()
