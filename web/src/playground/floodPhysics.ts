/**
 * Tsunami loads on the Rapier breakable assemblies.
 *
 * The 1-D shallow-water transect (shallowWater.ts) gives a flow depth and a
 * depth-averaged velocity along the inland (+y) axis. Each rigid body gets
 *   drag      F = ½ ρw Cd A |u_rel| u_rel   (per axis, wetted face area)
 *   buoyancy  B = ρw g V_sub                 (box volume below the flow surface)
 * applied at the wetted centroid every physics substep, so pieces that break
 * free are pushed, lifted, tumbled, and then settle under the scene gravity.
 *
 * Units: the water model is in metres and seconds; the landmark is drawn with
 * `scale` scene units per model metre. The scene runs a Froude-scaled gravity,
 * so loads are passed around as multiples of the body's weight (g units) and
 * turned into scene impulses with the scene gravity. `froude` is model seconds
 * per scene second, which converts body velocities into model velocities.
 */
import type { BodyState } from '../physics';
import { FloodExposure } from './floodExposure';

export const WATER_DENSITY = 1025;

/**
 * Tsunami design loads after ASCE 7-16 Chapter 6 (Tsunami Loads and Effects):
 * - flow speed u = Fr·√(g·h) with Fr = 1 at the shoreline (§6.6, energy grade line);
 *   the 1-D solver's bore runs at Fr 2–4, well above measured onshore flows (≈0.5–1.5 in
 *   2004 and 2011 video and survey analyses), so it sets depth, timing and direction only;
 * - sediment-laden fluid density ρs = ks·ρsw with ks = 1.1 (§6.8.4);
 * - drag coefficient Cd = 2.0: loads land on individual members and facing stones, which the
 *   standard treats as rectangular components (§6.10.2.2), not the whole-building Cd of Table 6.10-1;
 * - impulsive bore: 1.5 × the hydrodynamic load while the front first strikes (§6.10.2.3).
 */
export const asceTsunami = { froude: 1, densityFactor: 1.1, dragCoefficient: 2, boreFactor: 1.5, boreSeconds: 4 };
const G = 9.81;

/** The water column with its speed capped at the ASCE 7 design value u = Fr·√(g·h). */
export function designFlow(column: WaterColumn): WaterColumn {
  const cap = asceTsunami.froude * Math.sqrt(G * Math.max(0, column.depth));
  return { depth: column.depth, velocity: Math.sign(column.velocity) * Math.min(Math.abs(column.velocity), cap) };
}

export interface WaterColumn {
  /** Flow depth above the ground, model metres. */
  depth: number;
  /** Depth-averaged velocity along +y (inland), model metres per second. */
  velocity: number;
}

export interface HydroFrame {
  /** Fluid density (kg/m³); sediment-laden seawater under the design rules. */
  fluidDensity?: number;
  /** Scene units per model metre. */
  scale: number;
  /** Model seconds per scene second (Froude time scale). */
  froude: number;
}

export interface HydroMaterial {
  /** Bulk density of a body (kg/m³), including voids. */
  bodyDensity: number;
  dragCoefficient?: number;
  /** Bond friction coefficient for the dislodge check. */
  friction: number;
  /** Bond resistance beyond friction, as a multiple of the body's weight. */
  cohesion: number;
}

export interface HydroBody {
  position: readonly number[];
  rotation: readonly number[];
  halfExtents: readonly number[];
  /** Scene velocity. */
  velocity: readonly number[];
}

export interface HydroLoad {
  surfacePressurePa?: number;
  /** Drag per unit body weight (g units), physics frame axes. */
  drag: [number, number, number];
  /** Buoyancy per unit body weight (g units), upward. */
  buoyancy: number;
  /** Submerged fraction of the body's height. */
  wet: number;
  /** Scene z of the wetted centroid (where the load acts). */
  centerZ: number;
  /** Relative water velocity in scene units per scene second (caps a drag step). */
  relative: [number, number, number];
}

const dry: HydroLoad = { drag: [0, 0, 0], buoyancy: 0, wet: 0, centerZ: 0, relative: [0, 0, 0] };

/** World-axis half extents of a rotated box. */
export function rotatedHalfExtents(rotation: readonly number[], half: readonly number[]): [number, number, number] {
  const [x, y, z, w] = rotation;
  const m = [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
  return [0, 1, 2].map((r) =>
    Math.abs(m[3 * r]) * half[0] + Math.abs(m[3 * r + 1]) * half[1] + Math.abs(m[3 * r + 2]) * half[2]) as [number, number, number];
}

/** Drag and buoyancy on one box-shaped body standing on flat ground (z = 0). */
export function hydroLoad(body: HydroBody, water: WaterColumn, frame: HydroFrame, material: HydroMaterial): HydroLoad {
  const depth = Number.isFinite(water.depth) ? Math.max(0, water.depth) : 0;
  if (depth <= 0) return dry;
  const [ex, ey, ez] = rotatedHalfExtents(body.rotation, body.halfExtents);
  const bottom = body.position[2] - ez;
  const surface = depth * frame.scale;
  const wet = Math.min(1, Math.max(0, (surface - bottom) / Math.max(2 * ez, 1e-9)));
  if (wet <= 0) return dry;
  const s = frame.scale;
  const lx = 2 * ex / s, ly = 2 * ey / s, wetHeight = wet * 2 * ez / s;
  const volume = 8 * body.halfExtents[0] * body.halfExtents[1] * body.halfExtents[2] / (s * s * s);
  const mass = material.bodyDensity * Math.max(volume, 1e-12);
  const toModel = 1 / (s * frame.froude);
  const u = Number.isFinite(water.velocity) ? water.velocity : 0;
  const rel: [number, number, number] = [
    -body.velocity[0] * toModel,
    u - body.velocity[1] * toModel,
    -body.velocity[2] * toModel,
  ];
  const cd = material.dragCoefficient ?? 1.2;
  const area = [ly * wetHeight, lx * wetHeight, lx * ly];
  const rho = frame.fluidDensity ?? WATER_DENSITY;
  const drag = rel.map((r, k) => 0.5 * rho * cd * area[k] * Math.abs(r) * r / (mass * G)) as [number, number, number];
  return {
    drag,
    buoyancy: rho * volume * wet / mass,
    wet,
    centerZ: bottom + wet * ez,
    relative: rel.map((r) => r / toModel) as [number, number, number],
  };
}

/** Load per unit weight that would dislodge a bonded body (≥ 1 breaks its bonds). */
export function dislodgeDemand(load: HydroLoad, material: HydroMaterial): number {
  const push = Math.hypot(load.drag[0], load.drag[1]);
  if (push <= 0) return 0;
  const resistance = material.friction * Math.max(0, 1 - load.buoyancy - load.drag[2]) + material.cohesion;
  return push / Math.max(resistance, 1e-9);
}

interface FloodAssembly {
  getBody(id: string): BodyState;
  bodyVelocity(id: string): [number, number, number];
  isBodyDynamic(id: string): boolean;
  bodyHalfExtents(id: string): readonly [number, number, number];
  bodyMass(id: string): number;
  applyImpulse(id: string, impulse: { x: number; y: number; z: number }, point?: { x: number; y: number; z: number }): void;
  getJoints(): { id: string; bodyA: string; bodyB: string; intact: boolean }[];
}

/** What a physics sim exposes so the flood can drive it. */
export interface FloodTarget {
  readonly assembly: FloodAssembly;
  readonly bodyIds: readonly string[];
  /** Scene gravity (units/s²). */
  readonly gravity: number;
  readonly hydroMaterial: HydroMaterial;
  /** Optional per-body bulk density (kg/m³); defaults to hydroMaterial.bodyDensity. */
  densityOf?(id: string): number;
  setLoadHook(hook: ((dt: number) => void) | null): void;
  /** Load-path sims fold the loads into their own joint checks. */
  setHydroLoads?(loads: Map<string, HydroLoad> | null): void;
  /** Sims without a load-path check break bonds of bodies the flow dislodges. */
  breakJoints?(ids: string[]): number;
}

export interface FloodOptions {
  /** Water column at a physics-frame y (scene units from the landmark base). */
  field(y: number): WaterColumn;
  scale: number;
  froude: number;
  advanceWater?(modelSeconds: number): void;
  /** Exposed-face loading with the ASCE 7 tsunami design rules (asceTsunami). */
  surfaceImpact?: boolean;
  /** Substeps between dislodge checks. */
  checkEvery?: number;
}

/** Froude time scale: model seconds per scene second. */
export function floodFroude(sceneGravity: number, scale: number) {
  return Math.sqrt(Math.max(sceneGravity, 1e-9) / (G * Math.max(scale, 1e-12)));
}

export function attachFlood(target: FloodTarget, options: FloodOptions) {
  const design = options.surfaceImpact ? asceTsunami : null;
  const frame: HydroFrame = { scale: options.scale, froude: options.froude,
    fluidDensity: design ? design.densityFactor * WATER_DENSITY : WATER_DENSITY };
  /** Water column with the design flow speed: the solver's direction, capped at Fr·√(g·h). */
  const field = (y: number): WaterColumn => {
    const column = options.field(y);
    if (!design) return column;
    return designFlow(column);
  };
  let waterClock = 0;
  const firstWet = new Map<string, number>();
  const ownBodies = new Set(target.bodyIds);
  /**
   * Bodies still tied to the ground through intact joints: the standing building. A joint whose
   * other end is not a flood body (the ground) anchors its body; anchoring then spreads along
   * intact body-to-body joints.
   */
  function anchoredBodies() {
    const links = new Map<string, string[]>();
    const anchored = new Set<string>();
    for (const joint of target.assembly.getJoints()) {
      if (!joint.intact) continue;
      const a = ownBodies.has(joint.bodyA), b = ownBodies.has(joint.bodyB);
      if (a && b) {
        if (!links.has(joint.bodyA)) links.set(joint.bodyA, []);
        if (!links.has(joint.bodyB)) links.set(joint.bodyB, []);
        links.get(joint.bodyA)!.push(joint.bodyB);
        links.get(joint.bodyB)!.push(joint.bodyA);
      } else if (a) anchored.add(joint.bodyA);
      else if (b) anchored.add(joint.bodyB);
    }
    const queue = [...anchored];
    while (queue.length) for (const next of links.get(queue.pop()!) ?? []) if (!anchored.has(next)) { anchored.add(next); queue.push(next); }
    return anchored;
  }
  const material = target.hydroMaterial;
  const checkEvery = Math.max(1, options.checkEvery ?? 4);
  const loads = new Map<string, HydroLoad>();
  const exposure = new FloodExposure();
  let since = 0;
  const intactNow = () => target.assembly.getJoints().filter((joint) => joint.intact).length;
  const intactAtStart = intactNow();
  let peakDrag = 0;
  let wetBodies = 0;

  function hook(dt: number) {
    options.advanceWater?.(dt * frame.froude);
    waterClock += dt * frame.froude;
    loads.clear();
    const { assembly } = target;
    const submerged: {id: string; position: readonly number[]; half: readonly number[]; wet: number; velocity: number; dynamic: boolean; load: HydroLoad}[] = [];
    for (const id of target.bodyIds) {
      // Kinematic (buried) or parked bodies do not move; bonded ones still feel the
      // load through the joint checks below.
      const dynamic = assembly.isBodyDynamic(id);
      if (!dynamic && !target.setHydroLoads) continue;
      const pose = assembly.getBody(id);
      const half = assembly.bodyHalfExtents(id);
      const load = hydroLoad({ position: pose.position, rotation: pose.rotation, halfExtents: half,
        velocity: dynamic ? assembly.bodyVelocity(id) : [0, 0, 0] }, field(pose.position[1]), frame,
        { ...material, bodyDensity: target.densityOf?.(id) ?? material.bodyDensity,
          dragCoefficient: design ? design.dragCoefficient : material.dragCoefficient });
      if (load.wet <= 0) continue;
      submerged.push({id, position: pose.position, half: rotatedHalfExtents(pose.rotation, half), wet: load.wet,
        velocity: load.relative[1], dynamic, load});
    }
    // Only members still bonded into the building shelter each other. A freed stone pressed
    // against the next one hands its flow load to it through contact, which the exposure
    // grid approximates by exposing that next face, so facing peels progressively along the
    // flow. Freed debris is itself swept on both legs, since the 1-D column cannot route
    // water around the wall; otherwise a loose stone in the tower's lee would feel no backwash.
    // Kinematic members (Sather) are the standing building; jointed dynamic chunks (the grid and
    // structural models) count while a chain of intact joints still ties them to the ground.
    const anchored = options.surfaceImpact && submerged.some((surface) => surface.dynamic) ? anchoredBodies() : null;
    const standing = (surface: {id: string; dynamic: boolean}) => !surface.dynamic || !!anchored?.has(surface.id);
    const bonded = submerged.filter(standing);
    const shelter = options.surfaceImpact ? exposure.compute(bonded) : null;
    const exposed = shelter ? submerged.map((surface) => standing(surface) ? shelter[bonded.indexOf(surface)] : 1) : null;
    for (const [i, {id, position, dynamic, load}] of submerged.entries()) {
      if (exposed && design) {
        if (!firstWet.has(id)) firstWet.set(id, waterClock);
        const bore = load.relative[1] > 0 && waterClock - firstWet.get(id)! < design.boreSeconds ? design.boreFactor : 1;
        load.drag[0] *= bore;
        load.drag[1] *= exposed[i] * bore;
        // Stagnation against the face uses the undisturbed approach, not the slowed cell
        // where the 1-D column is already reading the flow behind the wall.
        let approach = Math.abs(load.relative[1]);
        for (const offset of [2, 5, 10]) {
          const column = field(position[1] - (load.relative[1] >= 0 ? offset : -offset) * frame.scale);
          approach = Math.max(approach, Math.abs(column.velocity));
        }
        // Pressure on the exposed face: ½ ρs Cd u², with the bore factor at the front.
        load.surfacePressurePa = 0.5 * frame.fluidDensity! * design.dragCoefficient * approach * approach * exposed[i] * bore;
      }
      loads.set(id, load);
      peakDrag = Math.max(peakDrag, Math.hypot(load.drag[0], load.drag[1]));
      if (!dynamic) continue;
      const m = assembly.bodyMass(id) * target.gravity * dt;
      // Drag cannot push a body past the water velocity in one substep.
      const impulse = load.drag.map((a, k) => {
        const dv = a * target.gravity * dt;
        const cap = Math.abs(load.relative[k]);
        return Math.sign(dv) * Math.min(Math.abs(dv), cap) * assembly.bodyMass(id);
      });
      impulse[2] += load.buoyancy * m;
      assembly.applyImpulse(id, { x: impulse[0], y: impulse[1], z: impulse[2] },
        { x: position[0], y: position[1], z: load.centerZ });
    }
    wetBodies = loads.size;
    target.setHydroLoads?.(loads.size ? loads : null);
    since += 1;
    if (since < checkEvery || !target.breakJoints) return;
    since = 0;
    const loose = new Set<string>();
    for (const [id, load] of loads) if (dislodgeDemand(load, material) >= 1) loose.add(id);
    if (!loose.size) return;
    const ids = assembly.getJoints()
      .filter((joint) => joint.intact && (loose.has(joint.bodyA) || loose.has(joint.bodyB)))
      .map((joint) => joint.id);
    if (ids.length) target.breakJoints(ids);
  }

  target.setLoadHook(hook);
  return {
    /** Bonds broken since the flood started (any cause: flow, gravity, impact). */
    get broken() { return intactAtStart - intactNow(); },
    get peakDrag() { return peakDrag; },
    get wetBodies() { return wetBodies; },
    loads,
    dispose() {
      target.setLoadHook(null);
      target.setHydroLoads?.(null);
    },
  };
}

export type FloodLoads = ReturnType<typeof attachFlood>;
