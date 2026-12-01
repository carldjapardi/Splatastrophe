#!/usr/bin/env python3
"""Sather Tower (Campanile) v2 decomposition: ~500 rigid members that follow the 1914 construction.

Ported from the offline 303k-body DEM study (campanile-m10-video: build_bodies.py / m10_campanile.py):
  * riveted steel frame core: 16 concrete-encased column strips and 4 perimeter girders per story,
    a floor slab and the stair/elevator core;
  * granite cladding shell: one story-high course of panels, 4 panels (2.2-2.6 m) per face;
  * open belfry: 4 steel corner piers, 8 granite round-arch screens, ~60 t of bells (4 bell frames);
  * crown ring (cornice + 10th-floor truss) and the hollow pyramid spire with its lantern and finial.
Bond laws (strains measured from the gravity-settled state, as in the DEM):
  mortar  tension 2.5e-4, shear 5e-4 + 0.7 x local compression strain
  steel   elastic-perfectly-plastic, yield 3.07e-4, fractures after 1.5% accumulated plastic strain
  tie     cladding cramps, 1e-4 (about 200 kPa effective at E = 2 GPa)
  weak    bonds across the original course splices are 0.35x those limits.
Used by structural_parts.py (build / assign / --report-only) for landmark `sather-tower`.
"""
from __future__ import annotations

import math

import numpy as np

MPU = 92.4
U = lambda m: m / MPU  # noqa: E731  metres -> model units

E_SOFT = 2.0e9
LAWS = {
    "granite-mortar": dict(
        density=2700, ductile=False, law="mortar", E=E_SOFT, eps_t=2.5e-4, eps_s=5.0e-4, mu=0.7,
        tensile=E_SOFT * 2.5e-4, cohesion=E_SOFT * 5.0e-4, friction=0.7, compressive=100e6,
        note="Sierra granite ashlar in lime-cement mortar. Opens in tension at 2.5e-4 strain; slides at 5e-4 + 0.7 x local compression (Mohr-Coulomb in strain form). Cracked beds still carry compression and friction."),
    "steel-frame": dict(
        density=7850, ductile=True, law="steel", E=E_SOFT, eps_y=3.0667e-4, eps_u=0.015, yield_=230e6, hinge_rotation=0.12,
        note="1914 riveted steel frame encased in concrete (smeared ~2% steel). Elastic-perfectly-plastic: yields at 3.07e-4, flows, fractures after 1.5% accumulated plastic strain."),
    "cladding-tie": dict(
        density=2700, ductile=False, law="tie", E=E_SOFT, eps_t=1.0e-4, eps_s=1.0e-4, mu=0.0,
        tensile=E_SOFT * 1.0e-4, cohesion=E_SOFT * 1.0e-4, friction=0.0, compressive=100e6,
        note="Metal cramps tying the facing back to the frame, ~200 kPa effective (1e-4 at E = 2 GPa). Brittle: the facing spalls once they go."),
}
WEAK_FACTOR = 0.35
STORY_Z = [0.0, 0.055, 0.11, 0.165, 0.22, 0.275, 0.33, 0.385, 0.44, 0.4925, 0.545, 0.595, 0.645]
WEAK_Z = [0.11, 0.22, 0.33, 0.44, 0.545, 0.645, 0.725, 0.78, 0.88]
BELFRY = (0.645, 0.725)
CROWN = (0.725, 0.78)
SPIRE_ROWS = [0.78, 0.83, 0.88, 0.93]
LANTERN = (0.93, 0.965, 1.0)

SOURCES = [
    "UC Berkeley Visitor Services, About the Campanile: 307 ft, steel frame encased in concrete and faced with granite, 500 tons of steel, ~12 million lb, braced on alternate levels for flexibility. https://visit.berkeley.edu/campus-attractions/campanile-sather-tower/history-campanile/about",
    "PCAD / Engineering News 1914-12-24 (Derleth): 303 ft above ground, base 33 ft square tapering to 30.5 ft at 189.5 ft, shaft to 224 ft then the crowning pyramid; 10 floors, stairs throughout, elevator to 7th floor; 16 columns on a grillage foundation; only the 4 corner columns continue above the 8th floor to the 10th, where trusses carry the pyramid; bracing in alternate bents only. https://pcad.lib.washington.edu/building/1687/",
    "UC Berkeley timeline / 2004 press release: 61-bell carillon above the 200-ft observation platform, bells 19 lb to 10,500 lb. https://visit.berkeley.edu/campus-attractions/campanile-sather-tower/history-campanile/history-timeline",
    "Offline study (Splatastrophe CB-7): 303,709-body DEM in NVIDIA Warp, 2.41M bonds, E = 2 GPa; M6.5 ~5% bonds broke, 0.44% bodies fell; M10 progressive top-down collapse. Laws ported here.",
]


def box(name, role, material, lo, hi, rationale, **extra):
    lo = [float(v) for v in lo]; hi = [float(v) for v in hi]
    assert all(h > l for l, h in zip(lo, hi)), (name, lo, hi)
    return dict(id=name, role=role, material=material, min=lo, max=hi, rationale=rationale, **extra)


def _split(a, b, n):
    e = np.linspace(a, b, n + 1)
    return list(zip(e[:-1], e[1:]))


def fit(P):
    t, w, dg, rs = U(0.75), U(0.9), U(0.9), U(1.4)
    ax = np.abs(P[:, :2]).max(1)

    def pct(z0, z1, q):
        m = (P[:, 2] >= z0) & (P[:, 2] < z1)
        return float(np.percentile(ax[m], q))

    parts = []
    for s in range(len(STORY_Z) - 1):
        z0, z1 = STORY_Z[s], STORY_Z[s + 1]
        n = s + 1
        face = pct(z0 + (0.03 if s == 0 else 0.0), z1, 50)        # shaft face (median), ignoring the plinth flare
        hb = pct(z0, z1, 99.5)                                     # outer facing incl. ornament / flare
        c = face - t                                               # outer face of the frame
        zt = z1 - dg
        lvl = dict(level=s)
        for k, (a, b) in enumerate(_split(-hb, hb, 4)):
            parts.append(box(f"s{n}-clad-e{k + 1}", "cladding", "granite-mortar", [c, a, z0], [hb, b, z1],
                f"Story {n} east granite facing panel {k + 1}/4 (incl. corner stone at the ends): one course high, set on its own mortar bed and tied back to the frame by cramps.", **lvl))
            parts.append(box(f"s{n}-clad-w{k + 1}", "cladding", "granite-mortar", [-hb, a, z0], [-c, b, z1],
                f"Story {n} west granite facing panel {k + 1}/4; self-weight goes down its beds, lateral load into the frame through the ties.", **lvl))
        for k, (a, b) in enumerate(_split(-c, c, 4)):
            parts.append(box(f"s{n}-clad-n{k + 1}", "cladding", "granite-mortar", [a, c, z0], [b, hb, z1],
                f"Story {n} north granite facing panel {k + 1}/4 between the corner stones; spalls once its beds crack and its cramps fail.", **lvl))
            parts.append(box(f"s{n}-clad-s{k + 1}", "cladding", "granite-mortar", [a, -hb, z0], [b, -c, z1],
                f"Story {n} south granite facing panel {k + 1}/4 between the corner stones.", **lvl))
        for k, (a, b) in enumerate(_split(-c, c, 4)):
            parts.append(box(f"s{n}-col-e{k + 1}", "column", "steel-frame", [c - w, a, z0], [c, b, zt],
                f"Story {n} east frame strip {k + 1}/4: riveted steel column (corner column at the ends) in its concrete encasement and backing; spliced to the column below through the girder.", **lvl))
            parts.append(box(f"s{n}-col-w{k + 1}", "column", "steel-frame", [-c, a, z0], [-c + w, b, zt],
                f"Story {n} west frame strip {k + 1}/4: encased steel column and backing wall.", **lvl))
        for k, (a, b) in enumerate(_split(-c + w, c - w, 4)):
            parts.append(box(f"s{n}-col-n{k + 1}", "column", "steel-frame", [a, c - w, z0], [b, c, zt],
                f"Story {n} north frame strip {k + 1}/4: encased intermediate steel column and backing wall.", **lvl))
            parts.append(box(f"s{n}-col-s{k + 1}", "column", "steel-frame", [a, -c, z0], [b, -c + w, zt],
                f"Story {n} south frame strip {k + 1}/4: encased intermediate steel column and backing wall.", **lvl))
        parts.append(box(f"s{n}-girder-e", "girder", "steel-frame", [c - w, -c, zt], [c, c, z1],
            f"Story {n} east spandrel girder at the floor line: ties the columns together and carries the floor edge.", **lvl))
        parts.append(box(f"s{n}-girder-w", "girder", "steel-frame", [-c, -c, zt], [-c + w, c, z1],
            f"Story {n} west spandrel girder at the floor line.", **lvl))
        parts.append(box(f"s{n}-girder-n", "girder", "steel-frame", [-c + w, c - w, zt], [c - w, c, z1],
            f"Story {n} north spandrel girder between the corner columns.", **lvl))
        parts.append(box(f"s{n}-girder-s", "girder", "steel-frame", [-c + w, -c, zt], [c - w, -c + w, z1],
            f"Story {n} south spandrel girder between the corner columns.", **lvl))
        parts.append(box(f"s{n}-floor", "floor", "steel-frame", [-c + w, -c + w, zt], [c - w, c - w, z1],
            f"Floor {n}: steel beams and concrete slab spanning the hollow shaft; a diaphragm that makes the story move as one.", **lvl))
        parts.append(box(f"s{n}-stair", "stair", "steel-frame", [-rs, -rs, z0], [rs, rs, zt],
            f"Story {n} stair and elevator core (steel stair flights inside a light shaft wall) resting on the floor below.", **lvl))

    b0, b1 = BELFRY
    hbf = pct(b0 + 0.005, b1 - 0.02, 50)
    p = U(2.3); screen = U(0.75)
    lvl = dict(level=len(STORY_Z) - 1)
    for name, sx, sy in [("ne", 1, 1), ("nw", -1, 1), ("se", 1, -1), ("sw", -1, -1)]:
        lo = [hbf - p if sx > 0 else -hbf, hbf - p if sy > 0 else -hbf, b0]
        hi = [hbf if sx > 0 else -hbf + p, hbf if sy > 0 else -hbf + p, b1]
        parts.append(box(f"belfry-pier-{name}", "pier", "steel-frame", lo, hi,
            "Belfry corner pier: one of the only 4 columns that continue above the 8th floor, granite-faced. The open arches make the belfry a soft story; these piers carry the crown and spire.", **lvl))
    for name, axis, sgn in [("e", 0, 1), ("w", 0, -1), ("n", 1, 1), ("s", 1, -1)]:
        o = 1 - axis
        for k, (a, b) in enumerate(_split(-hbf + p, hbf - p, 2)):
            lo = [0.0, 0.0, b0]; hi = [0.0, 0.0, b1]
            lo[o], hi[o] = a, b
            lo[axis], hi[axis] = (hbf - screen, hbf) if sgn > 0 else (-hbf, -hbf + screen)
            parts.append(box(f"belfry-arch-{name}{k + 1}", "arcade", "granite-mortar", lo, hi,
                "Granite round-arched opening (half of a face: arch ring, jamb and balustrade). Mostly void, brittle; sheds when the piers rack.", **lvl))
    bell = hbf - p - U(0.3)
    bh = U(3.5)
    for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1)]):
        lo = [0.0 if sx > 0 else -bell, 0.0 if sy > 0 else -bell, b0]
        hi = [bell if sx > 0 else 0.0, bell if sy > 0 else 0.0, b0 + bh]
        parts.append(box(f"bells-{k + 1}", "mass", "steel-frame", lo, hi,
            "A quarter of the 61-bell carillon (19 lb to 10,500 lb bronze, about 60 t in all) in its steel frame, bolted to the belfry floor. Heavy mass high on the tower.",
            mass_kg=15000.0, bells=True, level=len(STORY_Z) - 2))

    c0, c1 = CROWN
    hc = pct(c0, c1, 99.5)
    tr = U(1.6)
    lvl = dict(level=len(STORY_Z))
    for k, (a, b) in enumerate(_split(-hc, hc, 2)):
        parts.append(box(f"crown-e{k + 1}", "ring", "steel-frame", [hc - tr, a, c0], [hc, b, c1],
            "Crown ring: heavy granite cornice on the 10th-floor truss that gathers the pyramid onto the 4 corner piers.", **lvl))
        parts.append(box(f"crown-w{k + 1}", "ring", "steel-frame", [-hc, a, c0], [-hc + tr, b, c1],
            "Crown ring (west half side): cornice and truss chord.", **lvl))
    for k, (a, b) in enumerate(_split(-hc + tr, hc - tr, 2)):
        parts.append(box(f"crown-n{k + 1}", "ring", "steel-frame", [a, hc - tr, c0], [b, hc, c1],
            "Crown ring (north side): cornice and truss chord.", **lvl))
        parts.append(box(f"crown-s{k + 1}", "ring", "steel-frame", [a, -hc, c0], [b, -hc + tr, c1],
            "Crown ring (south side): cornice and truss chord.", **lvl))
    parts.append(box("crown-truss", "floor", "steel-frame", [-hc + tr, -hc + tr, c0], [hc - tr, hc - tr, c0 + U(1.2)],
        "10th-floor trusses and slab inside the crown ring; spans between the piers and picks up the spire base.", **lvl))

    ts = U(0.6)
    level = len(STORY_Z) + 1
    for r in range(len(SPIRE_ROWS) - 1):
        z0, z1 = SPIRE_ROWS[r], SPIRE_ROWS[r + 1]
        wb = pct(z0, z0 + 0.008, 99.5); wt = pct(z1 - 0.008, z1, 99.5)
        inner = wt - ts
        lvl = dict(level=level + r)
        if inner > U(1.0):
            parts.append(box(f"spire-{r + 1}-e", "spire", "steel-frame", [inner, -wb, z0], [wb, wb, z1],
                "Hollow pyramid face (marble/granite skin on a light steel truss), east side of this tier.", hollow=dict(wall_m=0.6, floors=0, stair=False), pyramid=True, **lvl))
            parts.append(box(f"spire-{r + 1}-w", "spire", "steel-frame", [-wb, -wb, z0], [-inner, wb, z1],
                "Hollow pyramid face, west side of this tier.", hollow=dict(wall_m=0.6, floors=0, stair=False), pyramid=True, **lvl))
            parts.append(box(f"spire-{r + 1}-n", "spire", "steel-frame", [-inner, inner, z0], [inner, wb, z1],
                "Hollow pyramid face, north side of this tier.", hollow=dict(wall_m=0.6, floors=0, stair=False), pyramid=True, **lvl))
            parts.append(box(f"spire-{r + 1}-s", "spire", "steel-frame", [-inner, -wb, z0], [inner, -inner, z1],
                "Hollow pyramid face, south side of this tier.", hollow=dict(wall_m=0.6, floors=0, stair=False), pyramid=True, **lvl))
        else:
            for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1)]):
                lo = [0.0 if sx > 0 else -wb, 0.0 if sy > 0 else -wb, z0]
                hi = [wb if sx > 0 else 0.0, wb if sy > 0 else 0.0, z1]
                parts.append(box(f"spire-{r + 1}-q{k + 1}", "spire", "steel-frame", lo, hi,
                    "Upper pyramid quarter: the tapering shell is nearly solid here.", hollow=dict(wall_m=0.6, floors=0, stair=False), pyramid=True, **lvl))
    l0, l1, l2 = LANTERN
    wl = pct(l0, l0 + 0.01, 99.5); wf = pct(l1, l1 + 0.01, 99.5)
    parts.append(box("lantern", "spire", "steel-frame", [-wl, -wl, l0], [wl, wl, l1],
        "Lantern at the pyramid tip, on the truss apex.", hollow=dict(wall_m=0.6, floors=0, stair=False), pyramid=True, level=level + 3))
    parts.append(box("finial", "spire", "steel-frame", [-wf, -wf, l1], [wf, wf, l2],
        "Finial: the slender tip of the spire.", hollow=dict(wall_m=0.6, floors=0, stair=False), pyramid=True, level=level + 4))
    masses(parts)
    return parts


def masses(parts):
    """Distribute the documented ~5,440 t (12 million lb, 500 t of steel) over the members."""
    out = {}
    for p in parts:
        lo, hi = np.array(p["min"]) * MPU, np.array(p["max"]) * MPU
        d = hi - lo; vol = float(d.prod())
        r = p["role"]
        if r == "cladding":
            out[p["id"]] = 2700 * vol * 0.85
        elif r == "column":
            out[p["id"]] = 2400 * vol * 0.8 + 2.4e3 * d[2]          # encased column + backing; ~2.4 t steel per metre
        elif r == "girder":
            out[p["id"]] = 2400 * vol * 0.75
        elif r == "floor":
            out[p["id"]] = 2400 * d[0] * d[1] * 0.22 + 6000           # slab + beams / truss
        elif r == "stair":
            out[p["id"]] = 2300 * 4 * d[0] * 0.15 * d[2] + 4000      # shaft wall + stair flights
        elif r == "pier":
            out[p["id"]] = 2500 * vol * 0.8
        elif r == "arcade":
            out[p["id"]] = 2700 * vol * 0.3
        elif r == "mass":
            out[p["id"]] = p["mass_kg"]
        elif r == "ring":
            out[p["id"]] = 2500 * vol * 0.85
        elif r == "spire":
            out[p["id"]] = 2600 * vol * 0.18 + 1500
        else:
            raise ValueError(r)
    spire = sum(v for k, v in out.items() if k.startswith(("spire", "lantern", "finial")))
    for k in out:   # the old 2-box spire weighed ~330 t (marble skin + truss)
        if k.startswith(("spire", "lantern", "finial")):
            out[k] *= 330e3 / spire
    total = sum(out.values()); target = 5.44e6
    bulk = sum(v for k, v in out.items() if "-clad-" in k or "-col-" in k or "-girder-" in k)
    s = (target - (total - bulk)) / bulk
    for p in parts:
        k = p["id"]
        if "-clad-" in k or "-col-" in k or "-girder-" in k:
            out[k] *= s
        p["mass_kg"] = float(out[k])


def joint_material(j, byid):
    up = byid[j["upper"]]; lo = byid.get(j["lower"])
    if lo is None:
        return "ground", ("granite-mortar" if up["material"] == "granite-mortar" else "steel-frame")
    roles = {up["role"], lo["role"]}
    granite = {up["material"], lo["material"]} & {"granite-mortar"}
    kind = "bed" if j["axis"] == 2 else "head"
    if granite and len({up["material"], lo["material"]}) == 2:
        # facing against the frame: cramps sideways, a mortar bed where stone bears on steel
        if j["axis"] != 2 and "arcade" not in roles:
            return "tie", "cladding-tie"
        return kind, "granite-mortar"
    if granite:
        return kind, "granite-mortar"
    return kind, "steel-frame"


def is_weak(j):
    return j["axis"] == 2 and any(abs(j["center"][2] - z) < 2e-4 for z in WEAK_Z)


def proposal():
    return dict(
        id="sather-tower", asset="sather-tower-surface-16a76405df80.sog", metersPerUnit=MPU,
        period_s=1.8, elf_k=1.4, spectral_g=0.55, sources=SOURCES,
        summary=("Steel-frame tower encased in concrete and faced with granite, split the way it was built: per story 16 encased "
                 "column strips, 4 spandrel girders, a floor and the stair core inside a shell of 16 story-high granite panels; an "
                 "open belfry on 4 steel corner piers with 8 granite arch screens and ~60 t of bells; the crown ring; and a hollow "
                 "pyramid spire with lantern and finial. Load path: spire -> crown ring -> 4 piers -> top girders -> column strips "
                 "-> grillage. The facing carries its own weight down its beds and is cramped to the frame."),
    )
