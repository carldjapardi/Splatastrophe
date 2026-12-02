/**
 * Structural-part earthquake: AI-proposed, splat-validated rigid members
 * (tower courses, cladding, belfry piers, columns, lintels, attic, sculpture)
 * instead of a uniform grid. See scripts/structural_parts.py for how the
 * layouts are made and docs/structural-parts.md for the engineering notes.
 *
 * Two layers:
 *  - Rapier carries the motion. Intact members are held by fixed joints;
 *    compression and friction between stones after a joint opens come from
 *    ordinary box contacts, which never break.
 *  - A load-path check, in SI units, decides when joints open. Gravity flows
 *    top-down through intact bed joints (lever-rule shares). Seismic demand
 *    is an equivalent lateral force (base shear = spectral_g * W distributed
 *    by m z^k) timed by the proxy oscillator. Each bed is checked as a
 *    no-/low-tension section (mortar tension), Mohr-Coulomb shear
 *    (cohesion + friction * normal force) and crushing. Steel connections
 *    use an N-M interaction and yield into plastic hinges (revolute joints
 *    with a stiff motor) that bend before they fracture.
 */
import { createBreakableAssembly, GROUND_ID, type BodyState } from '../physics';
import { ground as groundMotion, magnitudeExcess, quakeGravityPerHeight, quakeSupportStep, scenarioPga } from './quakeProxy';
import { quakeFrameLimits, type QuakeStepLimits } from './landmarkQuakeSim';
import type { HydroLoad, HydroMaterial } from './floodPhysics';
import { createBondedTowerSim, isBondedTowerLayout } from './bondedTowerSim';
import {
  applyMeteorImpact, assemblyCenterOfMass, meteorGroundRestitution,
  planMeteorStrike, stepMeteorPlow, type MeteorPlan, type PhysicsDrive,
} from './meteorStrike';

export interface StructuralMaterial {
  density: number;
  ductile: boolean;
  tensile?: number;
  cohesion?: number;
  friction?: number;
  compressive?: number;
  yield_?: number;
  hinge_rotation?: number;
  note?: string;
}

export interface StructuralPart {
  id: string;
  role: string;
  material: string;
  min: [number, number, number];
  max: [number, number, number];
  mass_kg: number;
  rationale: string;
}

export interface StructuralJoint {
  id: string;
  /** Upper / supported member. */
  bodyA: string;
  /** Lower / supporting member, or `__ground__`. */
  bodyB: string;
  kind: 'bed' | 'head' | 'tie' | 'ground';
  material: string;
  axis: 0 | 1 | 2;
  center: [number, number, number];
  /** Real-unit section: area m², side lengths m (first/second non-normal axis). */
  area: number;
  b: number;
  d: number;
  steel_area?: number;
  steel_depth?: number;
}

export interface StructuralLayoutJson {
  id: string;
  asset: string;
  metersPerUnit: number;
  seismic: { period_s: number; elf_k: number; spectral_g: number };
  materials: Record<string, StructuralMaterial>;
  parts: StructuralPart[];
  joints: StructuralJoint[];
  interior?: { count: number; spacing_m: number };
}

export interface StructuralChunk {
  id: string;
  index: number;
  pivot: [number, number, number];
  halfExtents: [number, number, number];
}

export const STATIC_CHUNK_ID = '__static__';
const G = 9.81;
const oscillator = { frequency: 2.25, damping: 0.05 };

export const structuralMaterial = {
  sceneDensity: 600,
  gravityFromHeight: (height: number) => quakeGravityPerHeight * height,
  linearDamping: 0.05,
  angularDamping: 0.2,
  friction: 0.7,
  restitution: 0.05,
  fixedTimestep: quakeSupportStep,
  brittleBreakAngle: 0.3,
  /** Rapier pose error that also opens a joint, in meters (real). */
  breakSeparationM: 0.35,
  tieSeparationM: 0.12,
};

/** Peak oscillator drift at strength 1, used to normalize the ELF timing signal. */
let referencePeak = 0;
function oscillatorPeak(): number {
  if (referencePeak) return referencePeak;
  const dt = 1 / 240, omega = 2 * Math.PI * oscillator.frequency;
  let ux = 0, uy = 0, vx = 0, vy = 0, peak = 1e-9;
  let prev = groundMotion(-dt, 1), here = groundMotion(0, 1);
  for (let t = 0; t < 4.8; t += dt) {
    const next = groundMotion(t + dt, 1);
    const ax = (next[0] - 2 * here[0] + prev[0]) / (dt * dt);
    const ay = (next[1] - 2 * here[1] + prev[1]) / (dt * dt);
    vx += dt * (-ax - 2 * oscillator.damping * omega * vx - omega * omega * ux);
    vy += dt * (-ay - 2 * oscillator.damping * omega * vy - omega * omega * uy);
    ux += vx * dt; uy += vy * dt;
    peak = Math.max(peak, Math.hypot(ux, uy));
    prev = here; here = next;
  }
  return (referencePeak = peak);
}

export function structuralStrength(): number {
  return scenarioPga() / 0.155023;
}

export interface StructuralQuakeSimOptions {
  /** Motion base in the SOG frame (center x/y, min z of the means AABB). */
  base: [number, number, number];
  strength?: number;
}

export async function loadStructuralLayout(path: string, signal?: AbortSignal): Promise<StructuralLayoutJson> {
  const response = await fetch(`${import.meta.env.BASE_URL}${path}`, { signal });
  if (!response.ok) throw new Error(`Structural layout could not be loaded (HTTP ${response.status})`);
  return response.json() as Promise<StructuralLayoutJson>;
}

export async function createStructuralQuakeSim(json: StructuralLayoutJson, options: StructuralQuakeSimOptions) {
  // Sather Tower v2: ~500 construction members with the DEM bond laws (bondedTowerSim.ts).
  if (isBondedTowerLayout(json)) return createBondedTowerSim(json, options);
  return createLoadPathSim(json, options);
}

async function createLoadPathSim(json: StructuralLayoutJson, options: StructuralQuakeSimOptions) {
  const mpu = json.metersPerUnit;
  const material = structuralMaterial;
  const groundTop = Math.min(...json.parts.map((part) => part.min[2])) - options.base[2];
  // Physics frame: landmark frame shifted so the ground top is z = 0.
  const toPhys = (p: readonly number[]): [number, number, number] =>
    [p[0] - options.base[0], p[1] - options.base[1], p[2] - options.base[2] - groundTop];
  const height = Math.max(...json.parts.map((part) => part.max[2])) - options.base[2] - groundTop;
  const gravity = material.gravityFromHeight(height);

  const chunks: StructuralChunk[] = [{ id: STATIC_CHUNK_ID, index: 0, pivot: [0, 0, 0], halfExtents: [0, 0, 0] }];
  const partIndex = new Map<string, number>();
  const realVolume = (part: StructuralPart) =>
    (part.max[0] - part.min[0]) * (part.max[1] - part.min[1]) * (part.max[2] - part.min[2]) * mpu ** 3;
  const meanDensity = json.parts.reduce((sum, part) => sum + part.mass_kg, 0)
    / json.parts.reduce((sum, part) => sum + realVolume(part), 0);
  for (const [i, part] of json.parts.entries()) {
    const center = toPhys(part.min.map((v, k) => 0.5 * (v + part.max[k])));
    chunks.push({
      id: part.id, index: i + 1,
      pivot: [center[0], center[1], center[2] + groundTop],
      halfExtents: [0.5 * (part.max[0] - part.min[0]), 0.5 * (part.max[1] - part.min[1]), 0.5 * (part.max[2] - part.min[2])],
    });
    partIndex.set(part.id, i);
  }
  const parts = json.parts;
  const massReal = parts.map((part) => part.mass_kg);
  const totalReal = massReal.reduce((a, b) => a + b, 0);
  const sceneDensity = parts.map((part) => material.sceneDensity * (part.mass_kg / realVolume(part)) / meanDensity);
  const minHalf = Math.min(...chunks.slice(1).map((chunk) => Math.min(...chunk.halfExtents)));

  const ghz = Math.max(0.25 * height, 0.15);
  const assembly = await createBreakableAssembly({
    gravity: [0, 0, -gravity],
    density: material.sceneDensity,
    friction: material.friction,
    restitution: material.restitution,
    linearDamping: material.linearDamping,
    angularDamping: material.angularDamping,
    fixedTimestep: material.fixedTimestep,
    groundHalfExtents: [Math.max(4 * height, 2), Math.max(4 * height, 2), ghz],
    bodies: parts.map((part, i) => {
      const chunk = chunks[i + 1];
      return {
        id: part.id,
        halfExtents: chunk.halfExtents,
        position: [chunk.pivot[0], chunk.pivot[1], chunk.pivot[2] - groundTop] as [number, number, number],
        density: sceneDensity[i],
      };
    }),
    joints: json.joints.map((joint) => {
      const c = toPhys(joint.center);
      const a = chunks[partIndex.get(joint.bodyA)! + 1];
      const anchorA: [number, number, number] = [c[0] - a.pivot[0], c[1] - a.pivot[1], c[2] - (a.pivot[2] - groundTop)];
      let anchorB: [number, number, number];
      if (joint.bodyB === GROUND_ID) anchorB = [c[0], c[1], c[2] + ghz];
      else {
        const b = chunks[partIndex.get(joint.bodyB)! + 1];
        anchorB = [c[0] - b.pivot[0], c[1] - b.pivot[1], c[2] - (b.pivot[2] - groundTop)];
      }
      const mat = json.materials[joint.material];
      const sep = (joint.kind === 'tie' ? material.tieSeparationM : material.breakSeparationM) / mpu;
      return {
        id: joint.id, bodyA: joint.bodyA, bodyB: joint.bodyB, anchorA, anchorB,
        breakSeparation: Math.max(sep, 0.2 * minHalf),
        breakAngle: mat.ductile ? 0.08 : material.brittleBreakAngle,
        hingeBreakAngle: mat.hinge_rotation ?? 0.12,
      };
    }),
  });

  // Scene-to-real moment scale for hinge motors: mass ratio * g ratio / mpu.
  const sceneMassTotal = parts.reduce((sum, _part, i) => sum + assembly.bodyMass(parts[i].id), 0);
  const momentToScene = (sceneMassTotal / totalReal) * (gravity / G) / mpu;

  // Seismic distribution: F_i = Cs W m_i z_i^k / sum m z^k (ASCE 7 ELF).
  const zRest = parts.map((part) => 0.5 * (part.min[2] + part.max[2]) * mpu - (options.base[2] + groundTop) * mpu);
  const k = json.seismic.elf_k;
  const sumMzk = parts.reduce((sum, _p, i) => sum + massReal[i] * Math.max(zRest[i], 0.1) ** k, 0);
  const elfShape = parts.map((_p, i) => totalReal * Math.max(zRest[i], 0.1) ** k / sumMzk);

  const jointsBy = {
    supports: new Map<string, StructuralJoint[]>(),
    others: new Map<string, StructuralJoint[]>(),
    /** Beds resting on this member (it is their bodyB). */
    carries: new Map<string, StructuralJoint[]>(),
  };
  for (const part of parts) { jointsBy.supports.set(part.id, []); jointsBy.others.set(part.id, []); jointsBy.carries.set(part.id, []); }
  for (const joint of json.joints) {
    if (joint.kind === 'bed' && joint.bodyB !== GROUND_ID) jointsBy.carries.get(joint.bodyB)!.push(joint);
    if (joint.kind === 'bed' || joint.kind === 'ground') jointsBy.supports.get(joint.bodyA)!.push(joint);
    else {
      jointsBy.others.get(joint.bodyA)!.push(joint);
      if (joint.bodyB !== GROUND_ID) jointsBy.others.get(joint.bodyB)!.push(joint);
    }
  }
  const tieCore = new Map<string, string>();
  for (const joint of json.joints) if (joint.kind === 'tie') {
    const a = parts[partIndex.get(joint.bodyA)!], b = parts[partIndex.get(joint.bodyB)!];
    if (a.role === 'cladding') tieCore.set(a.id, b.id); else if (b.role === 'cladding') tieCore.set(b.id, a.id);
  }
  const order = parts.map((_p, i) => i).sort((a, b) => zRest[b] - zRest[a]);

  const stress = new Float32Array(chunks.length);
  const release = new Float32Array(chunks.length).fill(Infinity);
  const lostSupport = new Uint8Array(chunks.length);
  const breakLog: string[] = [];
  const events: { time: number; joint: string; mode: string }[] = [];
  let time = 0, firstBreak = Infinity, lastStepMs = 0, lastSubsteps = 0, leftover = 0;
  let drive: PhysicsDrive = 'quake';
  let meteorPlan: MeteorPlan | null = null;
  let ux = 0, uy = 0, vx = 0, vy = 0, gax = 0, gay = 0;
  const grounded = new Set(parts.map((part) => part.id));
  let prevGround = groundMotion(-material.fixedTimestep, 1), hereGround = groundMotion(0, 1);
  let strength = options.strength ?? structuralStrength();
  const omega = 2 * Math.PI * oscillator.frequency;
  // Tsunami loads (floodPhysics.ts): per-substep hook and the latest drag/buoyancy in g units.
  let loadHook: ((dt: number) => void) | null = null;
  let hydroLoads: Map<string, HydroLoad> | null = null;

  function advanceOscillator(dt: number) {
    const next = groundMotion(time + dt, strength);
    const ax = (next[0] - 2 * hereGround[0] + prevGround[0]) / (dt * dt);
    const ay = (next[1] - 2 * hereGround[1] + prevGround[1]) / (dt * dt);
    gax = ax; gay = ay;
    vx += dt * (-ax - 2 * oscillator.damping * omega * vx - omega * omega * ux);
    vy += dt * (-ay - 2 * oscillator.damping * omega * vy - omega * omega * uy);
    ux += vx * dt; uy += vy * dt;
    prevGround = hereGround; hereGround = next;
  }

  const sectionFor = (joint: StructuralJoint) => {
    // b runs along the first non-normal axis, d along the second.
    const axes = [0, 1, 2].filter((a) => a !== joint.axis) as [number, number];
    return { axes, b: Math.max(joint.b, 1e-3), d: Math.max(joint.d, 1e-3), area: Math.max(joint.area, 1e-6) };
  };

  interface Packet { W: number; cx: number; cy: number; F: number; zF: number; mx: number; my: number }

  function evaluate() {
    const poses = new Map(assembly.getBodies().map((pose) => [pose.id, pose]));
    const intact = new Map(assembly.getJoints().map((joint) => [joint.id, joint]));
    const isIntact = (joint: StructuralJoint) => !!intact.get(joint.id)?.intact;
    const drift = Math.hypot(ux, uy);
    const peak = oscillatorPeak();
    const r = drift / peak; // ELF timing signal, scales with strength
    let dir: [number, number] = drift > 1e-12 ? [ux / drift, uy / drift] : [1, 0];
    const cs = json.seismic.spectral_g * r * longPeriodBoost();
    if (hydroLoads && cs < 1e-9) {
      // No shaking: the flow sets the lateral load direction.
      let fx = 0, fy = 0;
      for (const [id, load] of hydroLoads) {
        const m = massReal[partIndex.get(id) ?? -1] ?? 0;
        fx += m * load.drag[0]; fy += m * load.drag[1];
      }
      const f = Math.hypot(fx, fy);
      if (f > 0) dir = [fx / f, fy / f];
    }
    stress.fill(0);
    const toBreak = new Map<string, string>();
    const toYield = new Map<string, { axis: [number, number]; mp: number }>();
    const incoming: Packet[] = parts.map(() => ({ W: 0, cx: 0, cy: 0, F: 0, zF: 0, mx: 0, my: 0 }));
    const posReal = (id: string): [number, number, number] => {
      const p = poses.get(id)!.position;
      return [p[0] * mpu, p[1] * mpu, p[2] * mpu];
    };
    const jointWorld = (joint: StructuralJoint): [number, number, number] => {
      const c = toPhys(joint.center);
      if (joint.bodyB === GROUND_ID) return [c[0] * mpu, c[1] * mpu, c[2] * mpu];
      // Follow the supporting body so tilted stacks see their real eccentricity.
      const bPart = chunks[partIndex.get(joint.bodyB)! + 1];
      const pose = poses.get(joint.bodyB)!;
      const local = [c[0] - bPart.pivot[0], c[1] - bPart.pivot[1], c[2] - (bPart.pivot[2] - groundTop)];
      const q = pose.rotation;
      const t = [2 * (q[1] * local[2] - q[2] * local[1]), 2 * (q[2] * local[0] - q[0] * local[2]), 2 * (q[0] * local[1] - q[1] * local[0])];
      const w = [
        local[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]),
        local[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]),
        local[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0]),
      ];
      return [(pose.position[0] + w[0]) * mpu, (pose.position[1] + w[1]) * mpu, (pose.position[2] + w[2]) * mpu];
    };
    const demandOf = (joint: StructuralJoint, value: number, mode: string) => {
      const a = partIndex.get(joint.bodyA)! + 1;
      stress[a] = Math.max(stress[a], Math.min(value, 1.5));
      if (joint.bodyB !== GROUND_ID) {
        const b = partIndex.get(joint.bodyB)! + 1;
        stress[b] = Math.max(stress[b], Math.min(value, 1.5));
      }
      if (value >= 1 && !toBreak.has(joint.id)) toBreak.set(joint.id, mode);
    };

    for (const i of order) {
      const part = parts[i];
      const p = posReal(part.id);
      const own = incoming[i];
      // Lateral inertia of this member (only while it is still attached to something).
      const attached = jointsBy.supports.get(part.id)!.some(isIntact) || jointsBy.others.get(part.id)!.some(isIntact);
      let Fi = attached ? cs * elfShape[i] * massReal[i] * G : 0;
      // Floodwater: drag adds lateral load, buoyancy and uplift take weight off the beds.
      const load = attached || jointsBy.carries.get(part.id)!.some(isIntact) ? hydroLoads?.get(part.id) : undefined;
      // Drag acts at the wetted centroid, not the member's centre.
      const Fh = load ? Math.max(0, load.drag[0] * dir[0] + load.drag[1] * dir[1]) * massReal[i] * G : 0;
      const zi = Fi + Fh > 0 ? (Fi * p[2] + Fh * (load ? load.centerZ * mpu : p[2])) / (Fi + Fh) : p[2];
      Fi += Fh;
      const weight = massReal[i] * G * (load ? Math.max(0, 1 - load.buoyancy - Math.max(0, load.drag[2])) : 1);
      // Cladding hands its lateral load to the core through its ties.
      const core = tieCore.get(part.id);
      if (part.role === 'cladding' && core) {
        const ties = jointsBy.others.get(part.id)!.filter((joint) => joint.kind === 'tie' && isIntact(joint));
        for (const tie of ties) {
          const n = tie.axis === 0 ? Math.abs(dir[0]) : Math.abs(dir[1]);
          const tieDemand = (Fi / ties.length) * Math.max(n, 0.25) / (tie.area * (json.materials[tie.material].tensile ?? 1e4));
          demandOf(tie, tieDemand, 'tie pull-out');
        }
        if (ties.length) {
          // The facing is not a lateral load path: its own inertia and any
          // shear arriving from above go into the core through the ties.
          const ci = partIndex.get(core)!;
          const c = incoming[ci];
          const moved = Fi + own.F;
          c.zF = (c.zF * c.F + Fi * zi + own.F * own.zF) / Math.max(c.F + moved, 1e-9);
          c.F += moved;
          Fi = 0; own.F = 0;
        }
      }
      const W = Math.max(weight + own.W, 1e-9);
      const cx = (weight * p[0] + own.W * own.cx) / W;
      const cy = (weight * p[1] + own.W * own.cy) / W;
      const F = Fi + own.F;
      const zF = F > 0 ? (Fi * zi + own.F * own.zF) / F : p[2];
      const supports = jointsBy.supports.get(part.id)!.filter(isIntact);
      if (!supports.length) {
        // Hanging: weight goes into head joints / ties as shear on cohesion only.
        const holds = jointsBy.others.get(part.id)!.filter(isIntact);
        // Under flow, a member swept off its base also hangs from the beds it carries
        // (a column from its lintel), which then take the weight and drag in shear.
        if (load) for (const joint of jointsBy.carries.get(part.id)!) if (isIntact(joint)) holds.push(joint);
        for (const joint of holds) {
          const mat = json.materials[joint.material];
          const cap = mat.ductile ? 0.3 * (joint.steel_area ?? 0.02) * (mat.yield_ ?? 2e8) : (mat.cohesion ?? 1e5) * joint.area;
          demandOf(joint, (load ? Math.hypot(W, F) : W) / holds.length / cap, 'hanging shear');
        }
        continue;
      }
      // Lever-rule shares: minimum-norm f with sum f = 1 and sum f s = c.
      const s = supports.map((joint) => jointWorld(joint));
      const wts = supports.map((joint) => joint.area);
      const f = leverShares(s, wts, cx, cy);
      // Facing tied back to the core cannot lean: the ties take the
      // eccentricity, so the facing beds see only axial load and shear.
      const restrained = part.role === 'cladding' && jointsBy.others.get(part.id)!.some((joint) => joint.kind === 'tie' && isIntact(joint));
      if (restrained) { own.mx = 0; own.my = 0; }
      const rx = restrained ? 0 : cx - s.reduce((acc, sj, j) => acc + f[j] * sj[0], 0);
      const ry = restrained ? 0 : cy - s.reduce((acc, sj, j) => acc + f[j] * sj[1], 0);
      for (const [j, joint] of supports.entries()) {
        const N = f[j] * W, V = f[j] * F;
        const lever = Math.max(zF - s[j][2], 0);
        // Moment "arm" components: gravity residual (COM outside the support
        // hull, incl. tilt), moment carried from above, and lateral F * lever.
        const gx = N * rx + f[j] * own.mx, gy = N * ry + f[j] * own.my;
        const mx = gx + V * lever * dir[0]; // arm along x (bending about y)
        const my = gy + V * lever * dir[1];
        const mat = json.materials[joint.material];
        if (mat.ductile) {
          const As = joint.steel_area ?? 0.02, ds = Math.max(joint.steel_depth ?? 1, 0.1);
          const fy = mat.yield_ ?? 2.3e8;
          const mp = 1.15 * fy * As * ds / 3;
          const m = Math.hypot(mx, my);
          const axial = Math.min(Math.abs(N) / (fy * As), 0.9);
          const value = axial + m / mp;
          const a = partIndex.get(joint.bodyA)! + 1;
          stress[a] = Math.max(stress[a], Math.min(value, 1.5));
          const state = intact.get(joint.id)!;
          if (value >= 1 && !state.hinged && m > 0) toYield.set(joint.id, { axis: [-my / m, mx / m], mp: mp * (1 - axial) });
          if (V > 0.6 * fy * As * 0.5) demandOf(joint, V / (0.3 * fy * As), 'steel shear');
        } else {
          const { b, d, area } = sectionFor(joint);
          const sigmaBend = Math.abs(mx) * 6 / (d * b * b) + Math.abs(my) * 6 / (b * d * d);
          const tension = (sigmaBend - N / area) / (mat.tensile ?? 1e5);
          const shear = V / ((mat.cohesion ?? 1e5) * area + (mat.friction ?? 0.6) * N);
          const crush = (N / area + sigmaBend) / (mat.compressive ?? 3e7);
          const value = Math.max(tension, shear, crush);
          demandOf(joint, value, value === tension ? 'bed opens (tension)' : value === shear ? 'bed slides (Mohr-Coulomb)' : 'crushing');
        }
        if (joint.bodyB !== GROUND_ID) {
          // Load arrives at the bed itself; its residual moment travels with it.
          const lo = incoming[partIndex.get(joint.bodyB)!];
          const w = lo.W + N;
          lo.cx = (lo.cx * lo.W + s[j][0] * N) / Math.max(w, 1e-9);
          lo.cy = (lo.cy * lo.W + s[j][1] * N) / Math.max(w, 1e-9);
          lo.W = w;
          lo.mx += gx; lo.my += gy;
          lo.zF = (lo.zF * lo.F + zF * V) / Math.max(lo.F + V, 1e-9);
          lo.F += V;
        }
      }
    }
    // Head joints (vertical faces): out-of-plane opening from differential inertia.
    for (const joint of json.joints) {
      if (joint.kind !== 'head' || !isIntact(joint) || toBreak.has(joint.id)) continue;
      const mat = json.materials[joint.material];
      if (mat.ductile) continue;
      const ia = partIndex.get(joint.bodyA)!, ib = partIndex.get(joint.bodyB)!;
      const m = Math.min(massReal[ia], massReal[ib]);
      const a = cs * 0.5 * (elfShape[ia] + elfShape[ib]) * G;
      const n = joint.axis === 0 ? Math.abs(dir[0]) : joint.axis === 1 ? Math.abs(dir[1]) : 0;
      demandOf(joint, 0.5 * m * a * n / (joint.area * (mat.tensile ?? 1e5)), 'head joint opens');
    }

    let changed = false;
    for (const [id, info] of toYield) {
      if (toBreak.has(id)) continue;
      if (assembly.yieldJoint(id, { x: info.axis[0], y: info.axis[1], z: 0 }, info.mp * momentToScene)) {
        events.push({ time, joint: id, mode: 'plastic hinge' });
        if (time < firstBreak) firstBreak = time;
        changed = true;
      }
    }
    for (const [id, mode] of toBreak) {
      if (assembly.breakJoint(id)) {
        events.push({ time, joint: id, mode });
        if (breakLog.length < 12) breakLog.push(`${time.toFixed(2)}s ${id}: ${mode}`);
        if (time < firstBreak) firstBreak = time;
        changed = true;
      }
    }
    if (changed) markReleased();
  }

  function markReleased() {
    // Members no longer connected to the ground through intact joints are released.
    const intact = new Set(assembly.getJoints().filter((joint) => joint.intact).map((joint) => joint.id));
    const adj = new Map<string, string[]>(parts.map((part) => [part.id, []]));
    const grounded = new Set<string>();
    for (const joint of json.joints) {
      if (!intact.has(joint.id)) continue;
      if (joint.bodyB === GROUND_ID) { grounded.add(joint.bodyA); continue; }
      adj.get(joint.bodyA)!.push(joint.bodyB); adj.get(joint.bodyB)!.push(joint.bodyA);
    }
    const seen = new Set<string>(grounded);
    const stack = [...grounded];
    while (stack.length) for (const next of adj.get(stack.pop()!)!) if (!seen.has(next)) { seen.add(next); stack.push(next); }
    grounded.clear();
    for (const id of seen) grounded.add(id);
    for (const part of parts) {
      const index = partIndex.get(part.id)! + 1;
      if (!seen.has(part.id) && !Number.isFinite(release[index])) {
        release[index] = time;
        lostSupport[index] = jointsBy.supports.get(part.id)!.every((joint) => !intact.has(joint.id)) ? 1 : 0;
      }
    }
  }

  /**
   * Rapier joints are rigid, so a jointed structure would only feel the rigid
   * ground acceleration. Members still connected to the ground get the extra
   * (spectral - ground) acceleration from the ELF distribution, so hinges and
   * drifts in the animation match the load-path check.
   */
  /**
   * Above Mw 8 long-period spectral ordinates grow faster than PGA (the source corner
   * frequency drops), so flexible structures (T > 0.3 s) get up to +25% per magnitude unit.
   * 1 at or below Mw 8; the stiff Gate (T = 0.2 s) is unaffected.
   */
  function longPeriodBoost() {
    const e = magnitudeExcess(strength);
    return 1 + 0.25 * e * Math.min(1, Math.max(0, json.seismic.period_s - 0.3));
  }

  // Safety net for Mw 9 to 10: no body may exceed a few times free-fall speed from the
  // top, spin faster than 25 rad/s, or leave the ground slab.
  const maxLinear = 4 * Math.sqrt(2 * gravity * height), maxAngular = 25;

  function applyAmplification(dt: number) {
    const drift = Math.hypot(ux, uy);
    if (drift < 1e-12) return;
    const dir = [ux / drift, uy / drift];
    const cs = json.seismic.spectral_g * drift / oscillatorPeak() * longPeriodBoost();
    const groundG = Math.hypot(gax, gay) * height / gravity;
    for (const [i, part] of parts.entries()) {
      if (!grounded.has(part.id)) continue;
      const extra = Math.max(0, cs * elfShape[i] - groundG) * gravity;
      if (extra <= 0) continue;
      const impulse = assembly.bodyMass(part.id) * extra * dt;
      assembly.applyImpulse(part.id, { x: dir[0] * impulse, y: dir[1] * impulse, z: 0 });
    }
  }

  function runSubsteps(maxSubsteps: number, timeBudgetMs: number): number {
    const started = performance.now();
    const sub = material.fixedTimestep;
    const budget = Number.isFinite(timeBudgetMs) ? Math.max(0, timeBudgetMs) : Infinity;
    const cap = Math.max(0, Math.min(Math.floor(maxSubsteps), 120 * 60));
    let guard = 0, since = 0;
    while (leftover >= sub - 1e-12 && guard < cap) {
      if (performance.now() - started > budget) break;
      leftover -= sub;
      time += sub;
      loadHook?.(sub);
      if (drive === 'quake') {
        const g = groundMotion(time, strength);
        assembly.setGroundTranslation(g[0] * height, g[1] * height, -ghz);
        applyAmplification(sub);
        assembly.step(sub);
        assembly.clampMotion(maxLinear, maxAngular, -height);
        advanceOscillator(sub);
      } else {
        assembly.setGroundTranslation(0, 0, -ghz);
        assembly.step(sub);
        assembly.clampMotion(maxLinear, maxAngular, -height);
        assembly.dampenGroundBounce(0, meteorGroundRestitution, 0.06 * height);
      }
      if (meteorPlan) {
        const plowed = stepMeteorPlow(assembly, meteorPlan, time);
        if (plowed?.broken.length && firstBreak === Infinity) firstBreak = time;
      }
      guard += 1; since += 1;
      if (since === 4) { evaluate(); since = 0; }
    }
    if (since) evaluate();
    lastSubsteps = guard;
    lastStepMs = performance.now() - started;
    return guard;
  }

  const layout = { chunks, height, metersPerUnit: mpu, groundTop };
  const sim = {
    kind: 'structural' as const,
    layout,
    json,
    gravity,
    get time() { return time; },
    get firstBreak() { return firstBreak; },
    get lastStepMs() { return lastStepMs; },
    get lastSubsteps() { return lastSubsteps; },
    get breakLog() { return breakLog; },
    get events() { return events; },
    get chunkCount() { return chunks.length; },
    get stress() { return stress; },
    get release() { return release; },
    get groundDisplacement(): [number, number] { return [hereGround[0] * height, hereGround[1] * height]; },
    get strainLimit() { return 1; },
    assembly,
    bodyIds: parts.map((part) => part.id),
    /** Bulk density per part (mass over its bounding box), for buoyancy. */
    hydroMaterial: { bodyDensity: meanDensity, friction: 0.6, cohesion: 0.3 } as HydroMaterial,
    densityOf(id: string) { const i = partIndex.get(id); return i === undefined ? meanDensity : massReal[i] / realVolume(parts[i]); },
    setLoadHook(hook: ((dt: number) => void) | null) { loadHook = hook; },
    setHydroLoads(loads: Map<string, HydroLoad> | null) { hydroLoads = loads; },
    setStrength(value: number) { strength = Number.isFinite(value) ? Math.max(0, value) : structuralStrength(); },
    start(nextStrength?: number) {
      assembly.reset();
      drive = 'quake';
      time = 0; firstBreak = Infinity; lastStepMs = 0; lastSubsteps = 0; leftover = 0;
      meteorPlan = null;
      ux = uy = vx = vy = 0;
      stress.fill(0); release.fill(Infinity); lostSupport.fill(0);
      grounded.clear(); for (const part of parts) grounded.add(part.id);
      gax = gay = 0;
      breakLog.length = 0; events.length = 0;
      if (nextStrength !== undefined) sim.setStrength(nextStrength);
      else if (options.strength === undefined) sim.setStrength(structuralStrength());
      prevGround = groundMotion(-material.fixedTimestep, strength);
      hereGround = groundMotion(0, strength);
      assembly.setGroundTranslation(hereGround[0] * height, hereGround[1] * height, -ghz);
    },
    step(dt: number, limits?: QuakeStepLimits) {
      leftover += Number.isFinite(dt) ? Math.max(0, dt) : 0;
      runSubsteps(limits?.maxSubsteps ?? quakeFrameLimits.maxSubsteps, limits?.timeBudgetMs ?? quakeFrameLimits.timeBudgetMs);
      if (leftover > material.fixedTimestep) leftover = 0;
    },
    advanceTo(elapsed: number, limits?: QuakeStepLimits) {
      if (!Number.isFinite(elapsed)) return;
      const target = Math.max(0, elapsed);
      if (target + 1e-4 < time) {
        const was = drive;
        sim.start(strength);
        if (was === 'still') sim.setDrive('still');
      }
      if (target <= time + 1e-12) return;
      leftover = target - time;
      const defaultCap = Math.min(Math.ceil(leftover / material.fixedTimestep) + 2, 120 * 60);
      runSubsteps(limits?.maxSubsteps ?? defaultCap, limits?.timeBudgetMs ?? Infinity);
      if (limits && time < target - 1e-12) { time = target; leftover = 0; }
    },
    /** Poses in the landmark frame (origin at the motion base), static chunk first. */
    poses(): BodyState[] {
      const [gx, gy] = sim.groundDisplacement;
      const out: BodyState[] = [{ id: STATIC_CHUNK_ID, position: [gx, gy, 0], rotation: [0, 0, 0, 1] }];
      for (const pose of assembly.getBodies()) {
        out.push({ id: pose.id, position: [pose.position[0], pose.position[1], pose.position[2] + groundTop], rotation: pose.rotation });
      }
      return out;
    },
    pose(id: string): BodyState {
      return sim.poses().find((pose) => pose.id === id)!;
    },
    joints() { return assembly.getJoints(); },
    jointsIntact(): number { return assembly.getJoints().filter((joint) => joint.intact).length; },
    hingedCount(): number { return assembly.getJoints().filter((joint) => joint.intact && joint.hinged).length; },
    releaseForCell(_cell: number): { time: number; supportLost: boolean } {
      return { time: Number.isFinite(firstBreak) ? firstBreak : Infinity, supportLost: false };
    },
    setDrive(next: PhysicsDrive) {
      drive = next;
      if (drive === 'still') {
        hereGround = [0, 0];
        prevGround = [0, 0];
        assembly.setGroundTranslation(0, 0, -ghz);
      }
    },
    centerOfMass() {
      const [x, y, z] = assemblyCenterOfMass(assembly);
      return [x, y, z + groundTop] as [number, number, number];
    },
    applyMeteorStrike() {
      const xs = parts.map((part) => Math.abs(0.5 * (part.min[0] + part.max[0])));
      const ys = parts.map((part) => Math.abs(0.5 * (part.min[1] + part.max[1])));
      const plan = planMeteorStrike(assembly, {
        height,
        halfWidth: Math.max(0.05, ...xs),
        halfDepth: Math.max(0.05, ...ys),
        gravity,
      });
      meteorPlan = plan;
      const result = applyMeteorImpact(assembly, plan);
      if (result.broken.length && firstBreak === Infinity) firstBreak = time;
      return result;
    },
    dispose() { assembly.dispose(); },
  };
  sim.start(options.strength);
  return sim;
}

export type StructuralQuakeSim = Awaited<ReturnType<typeof createStructuralQuakeSim>>;

/**
 * Support shares for a resultant at (cx, cy): area-weighted, linear in the
 * support position (lever rule / rigid-cap distribution), non-negative via
 * a small active set. Collinear supports only constrain along their line.
 */
export function leverShares(s: readonly (readonly number[])[], w: readonly number[], cx: number, cy: number): number[] {
  const n = s.length;
  if (n === 1) return [1];
  let active = s.map(() => true);
  for (let iter = 0; iter < n; iter++) {
    let W = 0, mx = 0, my = 0;
    for (let j = 0; j < n; j++) if (active[j]) { W += w[j]; mx += w[j] * s[j][0]; my += w[j] * s[j][1]; }
    mx /= W; my /= W;
    let sxx = 0, syy = 0, sxy = 0;
    for (let j = 0; j < n; j++) if (active[j]) {
      const dx = s[j][0] - mx, dy = s[j][1] - my;
      sxx += w[j] * dx * dx; syy += w[j] * dy * dy; sxy += w[j] * dx * dy;
    }
    const eps = 1e-6 * (sxx + syy) + 1e-12;
    sxx += eps; syy += eps;
    const det = sxx * syy - sxy * sxy;
    const ex = cx - mx, ey = cy - my;
    const lx = W * (syy * ex - sxy * ey) / det, ly = W * (sxx * ey - sxy * ex) / det;
    const f = s.map((sj, j) => active[j] ? (w[j] / W) * (1 + lx * (sj[0] - mx) + ly * (sj[1] - my)) : 0);
    let worst = -1, worstValue = 0;
    for (let j = 0; j < n; j++) if (active[j] && f[j] < worstValue) { worst = j; worstValue = f[j]; }
    if (worst < 0 || active.filter(Boolean).length === 1) {
      const clamped = f.map((v) => Math.max(0, v));
      const sum = clamped.reduce((a, b) => a + b, 0);
      return sum > 0 ? clamped.map((v) => v / sum) : s.map(() => 1 / n);
    }
    active = active.map((a, j) => a && j !== worst);
  }
  return s.map(() => 1 / n);
}


