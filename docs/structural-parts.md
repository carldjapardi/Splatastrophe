# Structural parts (Sather Tower, Brandenburg Gate prototype)

Replaces the uniform grid clumps with engineering members for two landmarks. Each member is a Rapier rigid body
with its own density, and each joint uses a material model (`web/public/models/<id>-parts.json`).

## Pipeline
`web/scripts/structural_parts.py`
1. `proposal`: hand-written member proposal per landmark (`PROPOSALS`), made by Grok Bot from CPU renders of the
   SOG plus cited sources (no model API on the box). Every part carries a `rationale`.
2. `build`: refits the boxes to splat percentiles. Computes masses from section/material (hollow cores get walls,
   floors, stairs, an elevator shaft). Builds bed/head/tie/ground joints (min contact 0.2 m) with SI sections.
   Fills interiors with splats: solid members get a full prism; hollow members get shell, floors, stairs and
   bell-frame voxels; facing is filled to the surface profile. Packs with splat-transform.
3. `assign <sog>`: writes uint16 body ids in packed SOG order (`splat.index` / Morton order). 0 is the static
   ground/pavement chunk.
4. `--report-only <id>`: decodes the shipped SOG and checks the ids against a fresh assignment (used by the tests).

## Runtime (`web/src/playground/structuralQuakeSim.ts`)
Two layers:
- **Rapier carries the motion.** Joints are fixed joints. Once one opens, contacts and friction supply
  compression and sliding.
- **An SI load-path check decides when joints break.**
  - Gravity flows top-down through the bed joints. Each load is split by the lever rule (active-set
    `leverShares`) and applied at the bed location, with the residual moments carried down.
  - Seismic demand is ASCE 7 ELF: Cs = spectral_g x r(t), distributed by m z^k.
  - Brittle beds (stone): fail in tension when (sigma_bend - N/A) > f_t, in Mohr-Coulomb shear when
    V > cA + mu N, or by crushing.
  - Ductile joints (steel, copper): N-M interaction. Past Mp(1 - N/Ny) the joint becomes a rigid-plastic hinge
    (a revolute joint with a zero-velocity motor capped at the plastic moment) and fractures at `hingeBreakAngle`.
  - Ties (cladding cramps) fail by pull-out. Cladding lateral load is routed into the core.
  - Members still connected to the ground get the ELF demand that Rapier's rigid bodies miss, applied as
    per-substep impulses.

Calibration (assumed, not measured): strength 0.7 is about M5.5, 1.0 is M6.5, and 1.72 is about M8.

## Expected behaviour (8 s, headless)
| | M5.5 | M6.5 | M8 |
|---|---|---|---|
| Sather | cladding cracks, belfry piers yield | piers, crown and core hinge, about 1.4% lean, nothing falls | spire falls, level-2 cladding spalls |
| Gate | beds crack (rocking) | one guardhouse portico collapses, portal rocks but stands | both porticos and some upper drums/walls fall |

The results are chaotic: small parameter changes move which portico falls first.

## Mw 9 and 10 (stress test)
The slider goes up to Mw 10. Above Mw 8 the motion is extrapolated, not taken from a ground-motion model.
**Mw 10 is hypothetical: no fault on Earth is long enough to produce one.**
- **Amplitude:** PGA continues the Mw 7.75 to 8 log slope of the BSSA14 curve (x1.44 per magnitude unit).
  Strength is 2.47 at M9 and 3.54 at M10.
- **Duration:** the strong-shaking window grows by 60% per unit (3.4 s at M8, 5.4 s at M9, 7.5 s at M10),
  plus the 1.4 s tail.
- **Low-frequency content:** a long-period (0.7 to 1.1 Hz) ground sway is added. Long-period spectral demand
  rises an extra 25% per unit for flexible structures (T > 0.3 s), i.e. the Campanile but not the Gate.
- **Safety net:** each substep caps body speed at 4 x free-fall speed from the top and spin at 25 rad/s. Any body
  that leaves the ground slab is parked. The 8-substep / 10 ms frame cap is unchanged.

| | M9 | M10 |
|---|---|---|
| Sather | top story (belfry piers, arcades, crown, spire) and level-6/2 cladding fall onto the plaza; bells stay on the core | shaft breaks at the 4th course; upper half, bells and belfry fall; bottom 3 courses stand |
| Gate | entablature, attic and Quadriga drop; most upper drums and both porticos fall (about 60/72) | about 62/72 down, lower drums of groups 1/3/5 stand |
