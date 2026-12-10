/**
 * Bonded-tower earthquake for the Sather Tower (Campanile): ~500 construction members
 * (encased column strips, girders, floors, stair core, granite facing panels, belfry
 * piers and arches, bells, crown ring, spire tiers) with the bond laws of the offline
 * 303k-body DEM study (docs/structural-parts.md, scripts/sather_tower_v2.py).
 *
 * Rapier cannot step ~500 jointed bodies in real time (about 14 ms per substep), so the
 * standing tower is a reduced model and only broken-off pieces are rigid bodies:
 *
 *  - Standing tower: a chain of rigid links, one per story / belfry / crown / spire tier,
 *    tilting about the bed joints between them (2 axes). Every bed bond between two
 *    links is a fiber of that joint's section, with the DEM laws in strain form:
 *      mortar  opens at 2.5e-4 tension, slides at 5e-4 + 0.7 x local compression;
 *              once cracked it still bears in compression (it can only unload its
 *              gravity precompression), so a cracked course rocks on its edge;
 *      steel   elastic-perfectly-plastic, yield 3.07e-4, fractures after 1.5% plastic;
 *      ties    cladding cramps, 1e-4 (about 200 kPa at E = 2 GPa);
 *      weak    bonds on the original course splices are 0.35x as strong.
 *    The axial offset of each section is solved for vertical equilibrium every
 *    substep, so the neutral axis walks as fibers crack or yield. P-Delta and
 *    stiffness-proportional damping (implicit) are included. Strains are measured from
 *    the gravity-settled state (the pre-settle zeroes them), so nothing fails under
 *    gravity alone. Bonds inside a link (ties, head joints, girder seats) see the
 *    shear-lag strain between their two members from the neighbouring joint rotations.
 *    Members are kinematic Rapier boxes that follow the chain.
 *  - Broken-off pieces: members cut off from the ground through intact bonds become a
 *    dynamic Rapier body per bonded cluster (a compound of their boxes), so a falling
 *    belfry topples as one piece. When a cluster's contact deceleration exceeds the
 *    capacity of the bonds behind its contact layer, that layer breaks away and the
 *    rest keeps most of its momentum, which crushes the next layer (progressive
 *    collapse). Ground restitution is 0.15 and upward speeds are capped, so debris
 *    does not bounce.
 */
import { RAPIER, ensureRapier } from '../physics/rapier';
import type { BodyState, JointState } from '../physics';
import { ground as groundMotion, isUnderSiteStrength, magnitudeExcess, quakeGravityPerHeight, scenarioPga, shakingWindow, underSiteAccelerationG } from './quakeProxy';

/** The UI's magnitude slider as a strength (PGA / M6.5 PGA), like structuralStrength(). */
const sliderStrength = () => scenarioPga() / 0.155023;
import { quakeFrameLimits, type QuakeStepLimits } from './landmarkQuakeSim';
import type { HydroLoad, HydroMaterial } from './floodPhysics';
import { applyMeteorImpact, centerOfMass, planMeteorStrike, stepMeteorPlow, type MeteorPlan, type PhysicsDrive } from './meteorStrike';
import type { StructuralChunk, StructuralJoint, StructuralLayoutJson, StructuralMaterial, StructuralQuakeSimOptions } from './structuralQuakeSim';

const G = 9.81;
const STATIC_ID = '__static__';
const GROUND = '__ground__';
/** PGA of the proxy record at strength 1 (BSSA14 Mw 6.5, Rjb 15 km). */
const REFERENCE_PGA = 0.155023;

export interface BondLawMaterial extends StructuralMaterial {
  law?: 'mortar' | 'steel' | 'tie';
  E?: number;
  eps_t?: number;
  eps_s?: number;
  mu?: number;
  eps_y?: number;
  eps_u?: number;
}

export interface BondedJoint extends StructuralJoint {
  gauge_m?: number;
  weak?: boolean;
}

export interface BondedTowerLayoutJson extends StructuralLayoutJson {
  model: 'bonded-tower';
  bondLaws: { E: number; weakFactor: number; weakCourses?: number[] };
  materials: Record<string, BondLawMaterial>;
  joints: BondedJoint[];
}

export type ObstacleShape =
  | { kind: 'hull'; points: Float32Array; offset?: readonly [number, number, number]; rotation?: readonly [number, number, number, number] }
  | { kind: 'capsule'; halfHeight: number; radius: number; offset?: readonly [number, number, number]; rotation?: readonly [number, number, number, number] };

/** A kinematic body of convex shapes in the physics frame (scene units from the motion base, z up). */
export interface ObstacleSpec {
  position: readonly [number, number, number];
  rotation?: readonly [number, number, number, number];
  shapes: readonly ObstacleShape[];
}

export function isBondedTowerLayout(json: StructuralLayoutJson): json is BondedTowerLayoutJson {
  return (json as Partial<BondedTowerLayoutJson>).model === 'bonded-tower';
}

export const bondedTowerTuning = {
  sceneDensity: 600,
  /**
   * Scene gravity. The DEM study ran the playground's quake record in real seconds with real
   * gravity, so one scene second is one real second here (lambda = 1): the record's 2-4 Hz
   * content then excites the belfry and spire like it did offline, and debris falls at 1 g.
   */
  gravityFromHeight: (_height: number, metersPerUnit: number) => G / metersPerUnit,
  fixedTimestep: 1 / 120,
  /** Damping ratio of the first mode (riveted steel frame with granite facing). */
  damping: 0.04,
  /** Shear modulus over E for the bed shear strain. */
  shearModulusRatio: 0.4,
  /** A joint that has lost every tension fiber and rocks past this (rad) lets go. */
  rockingRelease: 0.035,
  friction: 0.7,
  groundFriction: 0.85,
  restitution: 0.1,
  groundRestitution: 0.15,
  /** Real-world speed caps for debris (m/s): upward, and upward near the ground. */
  upwardCap: 4,
  upwardCapNearGround: 1,
  /** Collider shrink, so touching members do not start in contact. */
  colliderShrink: 0.97,
  /** Non-gravity cluster deceleration (in g) below which bonds are never checked. */
  impactThresholdG: 1.5,
  /** Vertical PGA over horizontal PGA (the DEM's record). */
  verticalRatio: 0.6,
  /** Plastic hinge length (m): the offline DEM's bond length, over which steel flow localizes. */
  hingeLength: 0.25,
  /** Steel sections grow as (weight above / weight above this level)^power below it. */
  steelGradeLevel: 12,
  steelGradePower: 1,
  /** Calibrated (2): the lower shaft outlasts the belfry, so failure starts at the top like the DEM. */
  hingeGradePower: 2,
  /** Assumed out-of-plane anchorage capacity of the granite facing (Pa). Not calibrated. */
  veneerAnchoragePa: 60000,
};

/** Bond laws in strain form (also used by tests). */
export const bondLaw = {
  /** Mortar bed: tension opening and Mohr-Coulomb in strain form (DEM `lim = (eps_s + mu * conf) * weak`). */
  mortarFails(tension: number, shear: number, compression: number, m: { eps_t: number; eps_s: number; mu: number }, weak = 1) {
    if (tension >= m.eps_t * weak) return 'bed opens (tension)';
    if (shear >= (m.eps_s + m.mu * Math.max(0, compression)) * weak) return 'bed slides (Mohr-Coulomb)';
    return null;
  },
  /**
   * Elastic-perfectly-plastic steel: returns the new plastic offset and the accumulated
   * plastic strain; fractured once `accumulated >= eps_u * weak`.
   */
  steel(strain: number, plastic: number, accumulated: number, m: { eps_y: number; eps_u: number }, weak = 1) {
    const elastic = strain - plastic;
    let p = plastic, acc = accumulated;
    if (elastic > m.eps_y) { p += elastic - m.eps_y; acc += elastic - m.eps_y; }
    else if (elastic < -m.eps_y) { p -= -m.eps_y - elastic; acc += -m.eps_y - elastic; }
    return { plastic: p, accumulated: acc, stress: Math.max(-m.eps_y, Math.min(m.eps_y, strain - p)), fractured: acc >= m.eps_u * weak };
  },
};

const enum Law { Mortar = 0, Steel = 1, Tie = 2 }

interface Bond {
  index: number;
  id: string;
  a: number;
  /** -1 for the ground. */
  b: number;
  kind: StructuralJoint['kind'];
  law: Law;
  weak: number;
  area: number;
  gauge: number;
  k: number;
  /** Bond center, real metres, physics frame (ground top z = 0). */
  x: number; y: number; z: number;
  /** Interface (upper link index) for fibers between links, -1 inside a link. */
  iface: number;
  level: number;
  eps_t: number; eps_s: number; mu: number; eps_y: number; eps_u: number;
  broken: boolean;
  plastic: number;
  accumulated: number;
  yielded: boolean;
  N0: number;
  epsC0: number;
  demand: number;
}

interface Cluster {
  body: RAPIER.RigidBody;
  members: number[];
  massReal: number;
  prevLin: [number, number, number];
  prevAng: [number, number, number];
}

function invert(m: Float64Array, n: number): Float64Array<ArrayBuffer> {
  const a = Float64Array.from(m), inv = new Float64Array(n * n);
  for (let i = 0; i < n; i++) inv[i * n + i] = 1;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r * n + c]) > Math.abs(a[p * n + c])) p = r;
    if (p !== c) for (let k = 0; k < n; k++) {
      [a[c * n + k], a[p * n + k]] = [a[p * n + k], a[c * n + k]];
      [inv[c * n + k], inv[p * n + k]] = [inv[p * n + k], inv[c * n + k]];
    }
    const d = a[c * n + c] || 1e-30;
    for (let k = 0; k < n; k++) { a[c * n + k] /= d; inv[c * n + k] /= d; }
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = a[r * n + c];
      if (!f) continue;
      for (let k = 0; k < n; k++) { a[r * n + k] -= f * a[c * n + k]; inv[r * n + k] -= f * inv[c * n + k]; }
    }
  }
  return inv;
}

function quatFromRotationVector(rx: number, ry: number, rz: number): [number, number, number, number] {
  const angle = Math.hypot(rx, ry, rz);
  if (angle < 1e-12) return [0.5 * rx, 0.5 * ry, 0.5 * rz, 1];
  const s = Math.sin(0.5 * angle) / angle;
  return [rx * s, ry * s, rz * s, Math.cos(0.5 * angle)];
}

function rotateVec(q: readonly number[], v: readonly number[]): [number, number, number] {
  const t = [2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]), 2 * (q[0] * v[1] - q[1] * v[0])];
  return [
    v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]),
    v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]),
    v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0]),
  ];
}

export async function createBondedTowerSim(json: BondedTowerLayoutJson, options: StructuralQuakeSimOptions) {
  await ensureRapier();
  const tune = bondedTowerTuning;
  const mpu = json.metersPerUnit;
  const parts = json.parts;
  const n = parts.length;
  const E = json.bondLaws.E;
  const weakFactor = json.bondLaws.weakFactor;
  const groundTop = Math.min(...parts.map((part) => part.min[2])) - options.base[2];
  const toPhys = (p: readonly number[]): [number, number, number] =>
    [p[0] - options.base[0], p[1] - options.base[1], p[2] - options.base[2] - groundTop];
  const height = Math.max(...parts.map((part) => part.max[2])) - options.base[2] - groundTop;
  const gravity = tune.gravityFromHeight(height, mpu);
  /** Real seconds per scene second (Froude scaling of the scene gravity). */
  const lambda = Math.sqrt(gravity * mpu / G);
  const sub = tune.fixedTimestep;
  const dtReal = lambda * sub;

  // ---------------------------------------------------------------- members
  const partIndex = new Map(parts.map((part, i) => [part.id, i]));
  const chunks: StructuralChunk[] = [{ id: STATIC_ID, index: 0, pivot: [0, 0, 0], halfExtents: [0, 0, 0] }];
  const rest = parts.map((part) => toPhys(part.min.map((v, k) => 0.5 * (v + part.max[k]))));
  const half = parts.map((part) => [0, 1, 2].map((k) => 0.5 * (part.max[k] - part.min[k])) as [number, number, number]);
  for (const [i, part] of parts.entries()) {
    chunks.push({ id: part.id, index: i + 1, pivot: [rest[i][0], rest[i][1], rest[i][2] + groundTop], halfExtents: half[i] });
  }
  const massReal = parts.map((part) => part.mass_kg);
  const totalReal = massReal.reduce((a, b) => a + b, 0);
  const volume = half.map((h) => 8 * h[0] * h[1] * h[2]);
  const meanDensityReal = totalReal / volume.reduce((a, b) => a + b * mpu ** 3, 0);
  const sceneMass = massReal.map((m) => m * tune.sceneDensity / (meanDensityReal * mpu ** 3));
  const sceneToRealMass = totalReal / sceneMass.reduce((a, b) => a + b, 0);
  const level = parts.map((part) => (part as { level?: number }).level ?? 0);
  const L = Math.max(...level) + 1;
  const levelMembers: number[][] = Array.from({ length: L }, () => []);
  for (let i = 0; i < n; i++) levelMembers[level[i]].push(i);
  // Link base heights (real m): bottom of the members that define the link (not override members).
  const base = new Float64Array(L);
  for (let j = 0; j < L; j++) {
    const own = levelMembers[j].filter((i) => !(parts[i] as { bells?: boolean }).bells);
    base[j] = Math.min(...(own.length ? own : levelMembers[j]).map((i) => (rest[i][2] - half[i][2]) * mpu));
  }
  base[0] = 0;
  const linkH = new Float64Array(L);
  for (let j = 0; j < L; j++) linkH[j] = j + 1 < L ? base[j + 1] - base[j] : Math.max(...levelMembers[j].map((i) => (rest[i][2] + half[i][2]) * mpu)) - base[j];

  // ---------------------------------------------------------------- belfry racking
  // The belfry is an open arcade on four steel piers: it sways as a story (piers in double
  // curvature) long before the rigid-link tilts would let it. One sway DOF per axis carries it:
  // elastic 12EI/h^3 per pier, yielding at the steel limit plus the gravity rocking of the piers,
  // fracturing after the DEM's 1.5% plastic strain in a 0.25 m hinge at the (weak) pier splice.
  const piers = parts.map((part, i) => [part, i] as const).filter(([part]) => part.role === 'pier').map(([, i]) => i);
  const rackLevel = piers.length ? level[piers[0]] : -1;
  const rack = (() => {
    if (rackLevel < 0) return null;
    const h = linkH[rackLevel];
    let k = 0, c = 0;
    for (const i of piers) {
      const b = 2 * half[i][0] * mpu, d = 2 * half[i][1] * mpu;
      const Ip = 0.5 * (b * d ** 3 + d * b ** 3) / 12;
      k += 12 * (json.materials[parts[i].material].E ?? E) * Ip / h ** 3;
      c += 0.5 * 0.5 * (b + d) / piers.length;
    }
    const mat = json.materials[parts[piers[0]].material];
    const epsY = mat.eps_y ?? 3.07e-4, epsU = mat.eps_u ?? 0.015;
    const yieldDisp = epsY * h * h / (6 * c);
    const fractureDisp = epsU * weakFactor * tune.hingeLength * h / c;
    return { h, k, c, yieldDisp, fractureDisp, count: piers.length };
  })();
  /** Horizontal shape of the racking sway at height z (real m) in link j. */
  const rackShape = (j: number, z: number) => rack === null ? 0 : j > rackLevel ? 1 : j === rackLevel ? Math.min(1, Math.max(0, (z - base[j]) / rack.h)) : 0;
  let rackOn = false;
  const rackPlastic = [0, 0];
  let rackAccum = 0, rackWeight = 0;

  // ---------------------------------------------------------------- bonds
  const bonds: Bond[] = json.joints.map((joint, index) => {
    const a = partIndex.get(joint.bodyA)!;
    const b = joint.bodyB === GROUND ? -1 : partIndex.get(joint.bodyB)!;
    const mat = json.materials[joint.material];
    const law = mat.law === 'steel' ? Law.Steel : mat.law === 'tie' ? Law.Tie : Law.Mortar;
    const c = toPhys(joint.center);
    const la = level[a], lb = b < 0 ? -1 : level[b];
    const iface = joint.axis === 2 && (b < 0 ? la === 0 : Math.abs(la - lb) === 1) ? (b < 0 ? 0 : Math.max(la, lb)) : -1;
    // A bed between links stands for the flexibility of half of each link it joins, so its gauge is
    // the link spacing (strain = relative tilt x lever / spacing), not the member half-heights.
    const gauge = iface >= 0 ? 0.5 * (linkH[iface] + linkH[Math.max(0, iface - 1)]) : Math.max(joint.gauge_m ?? 1, 0.1);
    return {
      index, id: joint.id, a, b, kind: joint.kind, law, weak: joint.weak ? weakFactor : 1,
      area: Math.max(joint.area, 1e-4), gauge, k: (mat.E ?? E) * Math.max(joint.area, 1e-4) / gauge,
      x: c[0] * mpu, y: c[1] * mpu, z: c[2] * mpu, iface, level: iface >= 0 ? iface : la,
      eps_t: mat.eps_t ?? 2.5e-4, eps_s: mat.eps_s ?? 5e-4, mu: mat.mu ?? 0.7, eps_y: mat.eps_y ?? 3.07e-4,
      // Plastic flow localizes in a hinge as long as the DEM's bond (0.25 m), not over the whole gauge.
      eps_u: (mat.eps_u ?? 0.015) * Math.min(1, tune.hingeLength / gauge),
      broken: false, plastic: 0, accumulated: 0, yielded: false, N0: 0, epsC0: 0, demand: 0,
    };
  });
  // Column and girder sections grow with the gravity load they carry (the 1914 frame was sized
  // story by story): steel bonds at level j are scaled by (weight above j / weight above the
  // belfry floor)^p, never below 1. The granite facing is the same thickness all the way up.
  {
    const weightAt = new Float64Array(L + 1);
    for (let j = L - 1; j >= 0; j--) weightAt[j] = weightAt[j + 1] + levelMembers[j].reduce((s, i) => s + massReal[i], 0);
    const ref = weightAt[Math.min(L - 1, tune.steelGradeLevel)];
    for (const bond of bonds) if (bond.law === Law.Steel) {
      const scale = Math.max(1, (weightAt[bond.level] / ref) ** tune.steelGradePower);
      bond.area *= scale; bond.k *= scale;
      // Deeper built-up sections spread their plastic hinge over a longer length (Lp ~ depth / 2).
      bond.eps_u *= scale ** tune.hingeGradePower;
    }
  }
  const fibers: Bond[][] = Array.from({ length: L }, () => []);
  const intraByLevel: Bond[][] = Array.from({ length: L }, () => []);
  const bondsOf: Bond[][] = parts.map(() => []);
  for (const bond of bonds) {
    if (bond.iface >= 0) fibers[bond.iface].push(bond); else intraByLevel[bond.level].push(bond);
    bondsOf[bond.a].push(bond);
    if (bond.b >= 0) bondsOf[bond.b].push(bond);
  }
  const bondById = new Map(bonds.map((bond) => [bond.id, bond]));
  const fiberArea = fibers.map((list) => list.reduce((s, f) => s + f.area, 0));
  /** Own bending stiffness of a fiber patch (A^2/12 per axis), so a single central bond still resists tilt. */
  const ownRot = (f: Bond) => f.k * f.area / 12;
  const K0 = fibers.map((list) => list.reduce((s, f) => s + f.k * (f.x * f.x + f.y * f.y) * 0.5 + ownRot(f), 0));

  // ---------------------------------------------------------------- state
  const standing = new Uint8Array(n);
  const stress = new Float32Array(chunks.length);
  const release = new Float32Array(chunks.length).fill(Infinity);
  const breakLog: string[] = [];
  const events: { time: number; joint: string; mode: string }[] = [];
  let time = 0, firstBreak = Infinity, lastStepMs = 0, lastSubsteps = 0, leftover = 0, lastTarget = 0, lastChainMs = 0, lastRapierMs = 0;
  let drive: PhysicsDrive = 'quake';
  let meteorPlan: MeteorPlan | null = null;
  let strength = options.strength ?? sliderStrength();
  let pgaScale = 1;
  let loadHook: ((dt: number) => void) | null = null;
  let hydroLoads: Map<string, HydroLoad> | null = null;
  let hereGround: [number, number] = [0, 0];
  let groundAccel: [number, number] = [0, 0];

  // Chain state (real units): absolute tilts and rates per link, two axes.
  // Generalized coordinates per axis: link tilts 0..active-1, then the belfry racking sway (m) at index `active`.
  const phiX = new Float64Array(L + 1), phiY = new Float64Array(L + 1), velX = new Float64Array(L + 1), velY = new Float64Array(L + 1);
  const accX = new Float64Array(L + 1), accY = new Float64Array(L + 1);
  const delta0 = new Float64Array(L);
  let active = L;
  let M = new Float64Array((L + 1) * (L + 1)), A = new Float64Array((L + 1) * (L + 1));
  const linkMass = new Float64Array(L), linkCom = new Float64Array(L), pDelta = new Float64Array(L + 1), groundShare = new Float64Array(L + 1);
  let nSub = 8;
  const extQX = new Float64Array(L + 1), extQY = new Float64Array(L + 1);
  const extFX = new Float64Array(L), extFY = new Float64Array(L);
  let rockingSeen = 0;

  function rebuildChain() {
    const wasRack = rackOn ? [phiX[active], phiY[active], velX[active], velY[active]] : [0, 0, 0, 0];
    active = 0;
    while (active < L && levelMembers[active].some((i) => standing[i])) active += 1;
    const La = active;
    const Ix = new Float64Array(L), Iy = new Float64Array(L);
    for (let j = 0; j < L; j++) {
      let m = 0, zc = 0, xc = 0, yc = 0;
      for (const i of levelMembers[j]) if (standing[i]) { m += massReal[i]; zc += massReal[i] * rest[i][2] * mpu; xc += massReal[i] * rest[i][0] * mpu; yc += massReal[i] * rest[i][1] * mpu; }
      linkMass[j] = m;
      if (m <= 0) { linkCom[j] = 0; continue; }
      zc /= m; xc /= m; yc /= m;
      linkCom[j] = zc - base[j];
      let ix = 0, iy = 0;
      for (const i of levelMembers[j]) if (standing[i]) {
        const dx = rest[i][0] * mpu - xc, dy = rest[i][1] * mpu - yc, dz = rest[i][2] * mpu - zc;
        const hx = 2 * half[i][0] * mpu, hy = 2 * half[i][1] * mpu, hz = 2 * half[i][2] * mpu;
        iy += massReal[i] * (dx * dx + dz * dz + (hx * hx + hz * hz) / 12);
        ix += massReal[i] * (dy * dy + dz * dz + (hy * hy + hz * hz) / 12);
      }
      Ix[j] = ix; Iy[j] = iy;
    }
    const I = new Float64Array(L);
    for (let j = 0; j < L; j++) I[j] = 0.5 * (Ix[j] + Iy[j]);
    // D[j][a] = d X_j / d phi_a
    rackOn = rack !== null && !rackBroken && La > rackLevel + 1;
    const nq = La + (rackOn ? 1 : 0);
    nQ = nq;
    if (rackOn) [phiX[La], phiY[La], velX[La], velY[La]] = wasRack;
    const D = (j: number, a: number) => a === La ? rackShape(j, base[j] + linkCom[j]) : a < j ? linkH[a] : a === j ? linkCom[j] : 0;
    M = new Float64Array(nq * nq);
    for (let a = 0; a < nq; a++) for (let b = 0; b < nq; b++) {
      let s = a === b && a < La ? I[a] : 0;
      for (let j = 0; j < La; j++) s += linkMass[j] * D(j, a) * D(j, b);
      M[a * nq + b] = s;
    }
    for (let a = 0; a < La; a++) {
      let above = 0;
      for (let j = a + 1; j < La; j++) above += linkMass[j];
      pDelta[a] = G * (linkH[a] * above + linkCom[a] * linkMass[a]);
    }
    for (let a = 0; a < nq; a++) {
      let s = 0;
      for (let j = 0; j < La; j++) s += linkMass[j] * D(j, a);
      groundShare[a] = s;
    }
    if (rackOn) {
      rackWeight = 0;
      for (let j = rackLevel + 1; j < La; j++) rackWeight += linkMass[j] * G;
      rackWeight += 0.5 * linkMass[rackLevel] * G;
      pDelta[La] = 1.2 * rackWeight / rack!.h; // story P-delta (double-curvature piers)
    }
    // Gravity precompression of each fiber (uniform over the section), from the settled state.
    for (let k = 0; k < L; k++) {
      let W = 0;
      for (let j = k; j < La; j++) W += linkMass[j] * G;
      weightAbove[k] = W;
      for (const f of fibers[k]) { f.N0 = W * f.area / Math.max(fiberArea[k], 1e-9); f.epsC0 = f.N0 / (f.k * f.gauge); }
    }
    // Stiffness K (elastic, for damping and the stability estimate).
    const K = new Float64Array(nq * nq);
    for (let k = 0; k < La; k++) {
      const intact = fibers[k].filter((f) => !f.broken).length / Math.max(fibers[k].length, 1);
      const kk = K0[k] * Math.max(0.05, intact);
      K[k * nq + k] += kk;
      if (k > 0) { K[(k - 1) * nq + k - 1] += kk; K[k * nq + k - 1] -= kk; K[(k - 1) * nq + k] -= kk; }
    }
    if (rackOn) K[La * nq + La] = rack!.k;
    const Minv = invert(M, nq);
    // Lowest and highest modes by power iteration on Minv K and on K^-1 M.
    const MK = new Float64Array(nq * nq);
    for (let a = 0; a < nq; a++) for (let b = 0; b < nq; b++) { let s = 0; for (let c = 0; c < nq; c++) s += Minv[a * nq + c] * K[c * nq + b]; MK[a * nq + b] = s; }
    const power = (mat: Float64Array) => {
      let v = new Float64Array(nq).fill(1), lam = 0;
      for (let it = 0; it < 60; it++) {
        const w = new Float64Array(nq);
        for (let a = 0; a < nq; a++) { let s = 0; for (let b = 0; b < nq; b++) s += mat[a * nq + b] * v[b]; w[a] = s; }
        const norm = Math.hypot(...w) || 1e-30; lam = norm / (Math.hypot(...v) || 1); v = w.map((x) => x / norm);
      }
      return lam;
    };
    const wMax = Math.sqrt(Math.max(power(MK), 1e-9));
    const KinvM = new Float64Array(nq * nq);
    const Kinv = invert(K, nq);
    for (let a = 0; a < nq; a++) for (let b = 0; b < nq; b++) { let s = 0; for (let c = 0; c < nq; c++) s += Kinv[a * nq + c] * M[c * nq + b]; KinvM[a * nq + b] = s; }
    const w1 = 1 / Math.sqrt(Math.max(power(KinvM), 1e-12));
    if (!fundamental) fundamental = w1;
    nSub = Math.min(64, Math.max(4, Math.ceil(dtReal * wMax / 1.2)));
    const dt = dtReal / nSub;
    const beta = 2 * tune.damping / fundamental;
    const MC = new Float64Array(nq * nq);
    for (let i = 0; i < nq * nq; i++) MC[i] = M[i] + dt * beta * K[i];
    A = invert(MC, nq);
  }
  let fundamental = 0;
  let nQ = 0, rackBroken = false;
  /** Effective-gravity factor 1 + a_z/g from the vertical ground motion (DEM: 0.6 x PGA). */
  let vScale = 1;
  const weightAbove = new Float64Array(L);

  /** Axial offset for vertical equilibrium, then the restoring moments of interface k. */
  function sectionForces(k: number, dX: number, dY: number, commit: boolean): [number, number] {
    const list = fibers[k];
    if (!list.length) return [0, 0];
    const force = (f: Bond, d: number) => {
      const strain = (d - dX * f.x - dY * f.y) / f.gauge;
      if (f.broken) return Math.min(f.k * f.gauge * strain, f.N0);
      if (f.law === Law.Steel) {
        const e = strain - f.plastic;
        return f.k * f.gauge * Math.max(-f.eps_y, Math.min(f.eps_y, e));
      }
      return f.k * f.gauge * strain;
    };
    const slope = (f: Bond, d: number) => {
      const strain = (d - dX * f.x - dY * f.y) / f.gauge;
      if (f.broken) return f.k * f.gauge * strain < f.N0 ? f.k : 0;
      if (f.law === Law.Steel) { const e = strain - f.plastic; return Math.abs(e) < f.eps_y ? f.k : 0; }
      return f.k;
    };
    let d = delta0[k];
    let lo = -Infinity, hi = Infinity;
    for (let it = 0; it < 12; it++) {
      let g = 0, gp = 0;
      g = (vScale - 1) * weightAbove[k];
      for (const f of list) { g += force(f, d); gp += slope(f, d); }
      if (Math.abs(g) < 1e-7 * E * fiberArea[k]) break;
      if (g > 0) hi = Math.min(hi, d); else lo = Math.max(lo, d);
      let next = gp > 0 ? d - g / gp : (g > 0 ? d - 0.01 : d + 0.01);
      if (!(next > lo && next < hi)) next = Number.isFinite(lo) && Number.isFinite(hi) ? 0.5 * (lo + hi) : (g > 0 ? d - Math.max(0.01, Math.abs(d)) : d + Math.max(0.01, Math.abs(d)));
      d = next;
    }
    delta0[k] = d;
    let mx = 0, my = 0;
    for (const f of list) {
      const t = force(f, d);
      mx += t * f.x; my += t * f.y;
      if (!f.broken && !(f.law === Law.Steel && f.accumulated > 0 && Math.abs((d - dX * f.x - dY * f.y) / f.gauge - f.plastic) >= f.eps_y)) {
        mx -= ownRot(f) * dX; my -= ownRot(f) * dY;
      }
      if (commit && !f.broken) {
        const strain = (d - dX * f.x - dY * f.y) / f.gauge;
        if (f.law === Law.Steel) {
          const s = bondLaw.steel(strain, f.plastic, f.accumulated, f);
          f.plastic = s.plastic; f.accumulated = s.accumulated;
          f.demand = Math.max(f.demand, Math.abs(strain - f.plastic) / f.eps_y + f.accumulated / (f.eps_u * f.weak));
          if (s.accumulated > 0 && !f.yielded) { f.yielded = true; logEvent(f, 'steel yields', false); }
          if (s.fractured) breakBond(f, 'steel fractures');
        } else {
          f.demand = Math.max(f.demand, strain / (f.eps_t * f.weak));
          if (strain >= f.eps_t * f.weak) breakBond(f, f.law === Law.Tie ? 'tie fails' : 'bed opens (tension)');
        }
      }
    }
    return [mx, my];
  }

  const pending = { changed: false };
  function logEvent(bond: Bond, mode: string, counts = true) {
    events.push({ time, joint: bond.id, mode });
    if (breakLog.length < 12) breakLog.push(`${time.toFixed(2)}s ${bond.id}: ${mode}`);
    if (counts && time < firstBreak) firstBreak = time;
  }
  function breakBond(bond: Bond, mode: string) {
    if (bond.broken) return false;
    bond.broken = true;
    bond.demand = Math.max(bond.demand, 1);
    logEvent(bond, mode);
    pending.changed = true;
    return true;
  }

  /**
   * Standing members follow the kinematic chain, which does not collide with the ground.
   * When a toppling section reaches the ground, the members that strike it break off on
   * impact; settleTopology then hands them (and anything hanging only from them) to Rapier,
   * where they collide with the ground as debris instead of sinking through it.
   */
  const groundStrikeTolerance = 0.1; // metres of penetration before a member counts as striking
  function strikeGround() {
    let tilted = false;
    for (let j = 0; j < active; j++) if (Math.abs(phiX[j]) + Math.abs(phiY[j]) > 1e-3) { tilted = true; break; }
    if (!tilted) return;
    for (let i = 0; i < n; i++) {
      if (!standing[i]) continue;
      const { position, rotation: [x, y, z, w] } = standingPose(i);
      const reach = Math.abs(2 * (x * z - y * w)) * half[i][0] + Math.abs(2 * (y * z + x * w)) * half[i][1]
        + Math.abs(1 - 2 * (x * x + y * y)) * half[i][2];
      if ((position[2] - reach) * mpu > -groundStrikeTolerance) continue;
      for (const bond of bondsOf[i]) breakBond(bond, 'ground impact');
    }
  }

  // ---------------------------------------------------------------- chain step
  const QX = new Float64Array(L + 1), QY = new Float64Array(L + 1), RX = new Float64Array(L + 1), RY = new Float64Array(L + 1);
  function chainSubsteps(agx: number, agy: number) {
    const La = active;
    if (!La) return;
    const dt = dtReal / nSub;
    for (const list of fibers) for (const f of list) f.demand = 0;
    for (let s = 0; s < nSub; s++) {
      const last = s === nSub - 1;
      QX.fill(0); QY.fill(0);
      for (let k = 0; k < La; k++) {
        const dX = phiX[k] - (k ? phiX[k - 1] : 0), dY = phiY[k] - (k ? phiY[k - 1] : 0);
        const [mx, my] = sectionForces(k, dX, dY, true);
        QX[k] += mx; QY[k] += my;
        if (k) { QX[k - 1] -= mx; QY[k - 1] -= my; }
        void last;
      }
      for (let a = 0; a < La; a++) {
        QX[a] += vScale * pDelta[a] * Math.sin(phiX[a]) - agx * groundShare[a] + extQX[a];
        QY[a] += vScale * pDelta[a] * Math.sin(phiY[a]) - agy * groundShare[a] + extQY[a];
      }
      if (rackOn) {
        const [fx, fy] = rackForces();
        QX[La] = -fx + vScale * pDelta[La] * phiX[La] - agx * groundShare[La] + extQX[La];
        QY[La] = -fy + vScale * pDelta[La] * phiY[La] - agy * groundShare[La] + extQY[La];
      }
      const nq = nQ;
      for (let a = 0; a < nq; a++) {
        let rx = 0, ry = 0;
        for (let b = 0; b < nq; b++) { const m = M[a * nq + b]; rx += m * velX[b]; ry += m * velY[b]; }
        RX[a] = rx + dt * QX[a]; RY[a] = ry + dt * QY[a];
      }
      for (let a = 0; a < nq; a++) {
        let vx = 0, vy = 0;
        for (let b = 0; b < nq; b++) { const m = A[a * nq + b]; vx += m * RX[b]; vy += m * RY[b]; }
        accX[a] = (vx - velX[a]) / dt; accY[a] = (vy - velY[a]) / dt;
        velX[a] = vx; velY[a] = vy;
      }
      for (let a = 0; a < nq; a++) { phiX[a] += velX[a] * dt; phiY[a] += velY[a] * dt; }
    }
  }

  /** Belfry racking: elastic-perfectly-plastic per axis, capacity = steel yield + pier rocking. */
  function rackForces(): [number, number] {
    const r = rack!;
    const capacity = r.k * r.yieldDisp + vScale * rackWeight * 2 * r.c / r.h;
    const out: [number, number] = [0, 0];
    for (let axis = 0; axis < 2; axis++) {
      const u = axis ? phiY[active] : phiX[active];
      let f = r.k * (u - rackPlastic[axis]);
      if (Math.abs(f) > capacity) {
        const target = u - Math.sign(f) * capacity / r.k;
        rackAccum += Math.abs(target - rackPlastic[axis]);
        rackPlastic[axis] = target;
        f = Math.sign(f) * capacity;
      }
      out[axis] = f;
    }
    rackDemand = Math.max(rackDemand, Math.hypot(out[0], out[1]) / capacity, rackAccum / r.fractureDisp);
    if (rackAccum >= r.fractureDisp) fractureRack();
    return out;
  }
  let rackDemand = 0;
  function fractureRack() {
    if (rackBroken) return;
    rackBroken = true;
    // A racked-out pier is rubble top and bottom: every bond of the belfry-level members goes, so
    // the crown/spire block loses its seat and drops 7 m instead of resting on the pier stubs.
    for (const f of fibers[rackLevel]) breakBond(f, 'belfry piers fracture (racking)');
    for (const f of intraByLevel[rackLevel]) breakBond(f, 'belfry piers fracture (racking)');
    for (const i of levelMembers[rackLevel]) for (const f of bondsOf[i]) breakBond(f, 'belfry piers fracture (racking)');
  }

  /** Shear, intra-link bonds, flood demand, and rocking release (once per physics substep). */
  function checkBonds(agx: number, agy: number) {
    const La = active;
    // Shear at each interface from the absolute inertia of everything above it.
    let vx = 0, vy = 0;
    for (let k = La - 1; k >= 0; k--) {
      let ax = agx, ay = agy;
      for (let a = 0; a < La; a++) {
        const d = a < k ? linkH[a] : a === k ? linkCom[k] : 0;
        ax += d * accX[a]; ay += d * accY[a];
      }
      if (rackOn) { const d = rackShape(k, base[k] + linkCom[k]); ax += d * accX[La]; ay += d * accY[La]; }
      vx += linkMass[k] * ax - extFX[k]; vy += linkMass[k] * ay - extFY[k];
      const list = fibers[k];
      if (!list.length) continue;
      const gamma = Math.hypot(vx, vy) / (tune.shearModulusRatio * E * Math.max(fiberArea[k], 1e-9));
      const dX = phiX[k] - (k ? phiX[k - 1] : 0), dY = phiY[k] - (k ? phiY[k - 1] : 0);
      let tensionFibers = 0;
      for (const f of list) {
        if (f.broken) continue;
        if (f.law !== Law.Steel) {
          const strain = (delta0[k] - dX * f.x - dY * f.y) / f.gauge;
          const lim = (f.eps_s + f.mu * Math.max(0, f.epsC0 - strain)) * f.weak;
          f.demand = Math.max(f.demand, gamma / lim);
          if (gamma >= lim) { breakBond(f, f.law === Law.Tie ? 'tie fails' : 'bed slides (Mohr-Coulomb)'); continue; }
        }
        tensionFibers += 1;
      }
      if (!tensionFibers && Math.hypot(dX, dY) > tune.rockingRelease) {
        rockingSeen += 1;
        for (const f of list) if (!f.broken) breakBond(f, 'rocking release');
      }
    }
    // Bonds inside a link: shear lag between the two members, from the joints above and below.
    for (let j = 0; j < La; j++) {
      const list = intraByLevel[j];
      if (!list.length) continue;
      const below = [phiX[j] - (j ? phiX[j - 1] : 0), phiY[j] - (j ? phiY[j - 1] : 0)];
      const above = j + 1 < La ? [phiX[j + 1] - phiX[j], phiY[j + 1] - phiY[j]] : below;
      const kx = 0.5 * (below[0] + above[0]) / linkH[j], ky = 0.5 * (below[1] + above[1]) / linkH[j];
      for (const f of list) {
        if (f.broken || !standing[f.a] || (f.b >= 0 && !standing[f.b])) continue;
        let strain: number;
        if (f.kind === 'bed') strain = -(kx * f.x + ky * f.y); // flexural strain at the seat
        else {
          const pa = rest[f.a], pb = rest[f.b];
          strain = (kx * (pa[0] - pb[0]) + ky * (pa[1] - pb[1])) * mpu;
        }
        demandIntra(f, strain);
      }
    }
    // Floodwater pushing on bonded members.
    if (hydroLoads) for (const [id, load] of hydroLoads) {
      const i = partIndex.get(id);
      if (i === undefined || !standing[i]) continue;
      if (parts[i].role === 'cladding' && (load.surfacePressurePa ?? 0) >= tune.veneerAnchoragePa) {
        for (const bond of bondsOf[i]) if (!bond.broken) breakBond(bond, 'flood: facing anchorage fails');
        continue;
      }
      const F = Math.hypot(load.drag[0], load.drag[1]) * massReal[i] * G;
      if (F <= 0) continue;
      const own = bondsOf[i].filter((b) => !b.broken);
      const area = own.reduce((s, b) => s + b.area, 0);
      if (!area) continue;
      const eps = F / (tune.shearModulusRatio * E * area);
      for (const b of own) {
        if (b.law === Law.Steel) {
          const s = bondLaw.steel(eps, b.plastic, b.accumulated, b, b.weak);
          b.plastic = s.plastic; b.accumulated = s.accumulated;
          if (s.fractured) breakBond(b, 'flood: steel fractures');
        } else if (eps >= (b.eps_s + b.mu * b.epsC0) * b.weak) breakBond(b, 'flood: bond slides');
      }
    }
  }

  function demandIntra(f: Bond, strain: number) {
    if (f.law === Law.Steel) {
      const s = bondLaw.steel(strain, f.plastic, f.accumulated, f, f.weak);
      f.plastic = s.plastic; f.accumulated = s.accumulated;
      f.demand = Math.abs(strain - f.plastic) / f.eps_y + f.accumulated / (f.eps_u * f.weak);
      if (s.fractured) breakBond(f, 'steel fractures');
      return;
    }
    const lim = (f.law === Law.Tie ? f.eps_t : f.kind === 'bed' ? f.eps_t : f.eps_s) * f.weak;
    f.demand = Math.abs(strain) / lim;
    if (Math.abs(strain) >= lim) breakBond(f, f.law === Law.Tie ? 'tie fails' : f.kind === 'bed' ? 'bed opens (tension)' : 'head joint opens');
  }

  // ---------------------------------------------------------------- Rapier
  let world: RAPIER.World;
  let groundBody: RAPIER.RigidBody;
  const kin: (RAPIER.RigidBody | null)[] = new Array(n).fill(null);
  const colliderOf: (RAPIER.Collider | null)[] = new Array(n).fill(null);
  const ownerOfCollider = new Map<number, number>();
  const clusterOf: (Cluster | null)[] = new Array(n).fill(null);
  const clusters = new Set<Cluster>();
  const parked = new Uint8Array(n);
  let dynamicCount = 0;
  const ghz = Math.max(0.25 * height, 0.15);
  // Half-width of the ground slab: wide enough that tsunami debris carried up to ~10 tower
  // heights inland stays on the ground (and comes back with the backwash) instead of parking.
  const slab = Math.max(10 * height, 2);
  const maxLinear = 4 * Math.sqrt(2 * gravity * height), maxAngular = 25;
  const toScene = lambda / mpu; // real m/s -> scene units/s

  function colliderDesc(i: number) {
    const s = tune.colliderShrink;
    return RAPIER.ColliderDesc.cuboid(half[i][0] * s, half[i][1] * s, half[i][2] * s)
      .setDensity(sceneMass[i] / volume[i]).setFriction(tune.friction).setRestitution(tune.restitution);
  }

  function buildWorld() {
    world?.free();
    world = new RAPIER.World({ x: 0, y: 0, z: -gravity });
    world.timestep = sub;
    world.lengthUnit = 0.02;
    groundBody = world.createRigidBody(RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(0, 0, -ghz));
    world.createCollider(RAPIER.ColliderDesc.cuboid(slab, slab, ghz).setFriction(tune.groundFriction).setRestitution(tune.groundRestitution), groundBody);
    ownerOfCollider.clear();
    clusters.clear();
    for (let i = 0; i < n; i++) {
      const body = world.createRigidBody(RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(rest[i][0], rest[i][1], rest[i][2]));
      const collider = world.createCollider(colliderDesc(i), body);
      kin[i] = body; colliderOf[i] = collider; clusterOf[i] = null;
      ownerOfCollider.set(collider.handle, i);
    }
    dynamicCount = 0;
    obstacleBodies = obstacles.map(createObstacle);
  }

  // Extra kinematic colliders that stand next to the tower (the giant cat and its paw). Their specs
  // outlive world rebuilds; only released debris collides with them (the standing chain is kinematic).
  let obstacles: ObstacleSpec[] = [];
  let obstacleBodies: RAPIER.RigidBody[] = [];
  function createObstacle(spec: ObstacleSpec) {
    const [x, y, z] = spec.position, [qx, qy, qz, qw] = spec.rotation ?? [0, 0, 0, 1];
    const body = world.createRigidBody(RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(x, y, z).setRotation({ x: qx, y: qy, z: qz, w: qw }));
    for (const shape of spec.shapes) {
      const desc = shape.kind === 'hull'
        ? RAPIER.ColliderDesc.convexHull(shape.points)
        : RAPIER.ColliderDesc.capsule(shape.halfHeight, shape.radius);
      if (!desc) continue;
      const [ox, oy, oz] = shape.offset ?? [0, 0, 0], [rx, ry, rz, rw] = shape.rotation ?? [0, 0, 0, 1];
      world.createCollider(desc.setTranslation(ox, oy, oz).setRotation({ x: rx, y: ry, z: rz, w: rw })
        .setFriction(tune.friction).setRestitution(tune.restitution), body);
    }
    return body;
  }

  /** Standing member pose (physics frame, scene units) from the chain. */
  function standingPose(i: number): { position: [number, number, number]; rotation: [number, number, number, number] } {
    const j = level[i];
    let ux = 0, uy = 0, uz = 0;
    for (let a = 0; a < j && a < active; a++) {
      ux += linkH[a] * Math.sin(phiX[a]); uy += linkH[a] * Math.sin(phiY[a]);
      uz += linkH[a] * (Math.cos(phiX[a]) * Math.cos(phiY[a]) - 1);
    }
    if (rackOn) { const sh = rackShape(j, rest[i][2] * mpu); ux += sh * phiX[active]; uy += sh * phiY[active]; }
    const fx = j < active ? phiX[j] : 0, fy = j < active ? phiY[j] : 0;
    const q = quatFromRotationVector(-fy, fx, 0);
    const local = [rest[i][0], rest[i][1], rest[i][2] - base[j] / mpu];
    const r = rotateVec(q, local);
    return {
      position: [ux / mpu + r[0], uy / mpu + r[1], base[j] / mpu + uz / mpu + r[2]],
      rotation: q,
    };
  }
  function standingVelocity(i: number): [number, number, number] {
    const j = level[i];
    let vx = 0, vy = 0;
    for (let a = 0; a < j && a < active; a++) { vx += linkH[a] * velX[a]; vy += linkH[a] * velY[a]; }
    if (rackOn) { const sh = rackShape(j, rest[i][2] * mpu); vx += sh * velX[active]; vy += sh * velY[active]; }
    const wx = j < active ? velX[j] : 0, wy = j < active ? velY[j] : 0;
    const z = rest[i][2] * mpu - base[j];
    vx += wx * z; vy += wy * z;
    const vz = -(wx * rest[i][0] + wy * rest[i][1]) * mpu;
    return [vx * toScene, vy * toScene, vz * toScene];
  }
  function groundMotionScale() { return isUnderSiteStrength(strength) ? gravity / quakeGravityPerHeight : height; }
  function hereGroundScene(): [number, number] {
    const scale = groundMotionScale();
    return [hereGround[0] * scale, hereGround[1] * scale];
  }

  function syncKinematic(teleport: boolean) {
    if (teleport) {
      groundBody.setTranslation({ x: 0, y: 0, z: -ghz }, false);
    }
    for (let i = 0; i < n; i++) {
      const body = kin[i];
      if (!body || !standing[i]) continue;
      const pose = standingPose(i);
      const t = { x: pose.position[0], y: pose.position[1], z: pose.position[2] };
      const r = { x: pose.rotation[0], y: pose.rotation[1], z: pose.rotation[2], w: pose.rotation[3] };
      if (teleport) { body.setTranslation(t, false); body.setRotation(r, false); }
      body.setNextKinematicTranslation(t); body.setNextKinematicRotation(r);
    }
  }

  function makeCluster(members: number[], poses: Map<number, { p: number[]; q: number[]; v: number[] }>, w: number[]) {
    let m = 0; const c = [0, 0, 0];
    for (const i of members) { const p = poses.get(i)!.p; m += sceneMass[i]; for (let k = 0; k < 3; k++) c[k] += sceneMass[i] * p[k]; }
    for (let k = 0; k < 3; k++) c[k] /= m;
    let vx = 0, vy = 0, vz = 0;
    for (const i of members) { const v = poses.get(i)!.v; vx += sceneMass[i] * v[0]; vy += sceneMass[i] * v[1]; vz += sceneMass[i] * v[2]; }
    const body = world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setTranslation(c[0], c[1], c[2])
      .setLinvel(vx / m, vy / m, vz / m).setAngvel({ x: w[0], y: w[1], z: w[2] })
      .setLinearDamping(0.05).setAngularDamping(0.2).setCcdEnabled(false).setCanSleep(true));
    const cluster: Cluster = { body, members: [...members], massReal: members.reduce((s, i) => s + massReal[i], 0), prevLin: [vx / m, vy / m, vz / m], prevAng: [w[0], w[1], w[2]] };
    for (const i of members) {
      const pose = poses.get(i)!;
      const desc = colliderDesc(i).setTranslation(pose.p[0] - c[0], pose.p[1] - c[1], pose.p[2] - c[2])
        .setRotation({ x: pose.q[0], y: pose.q[1], z: pose.q[2], w: pose.q[3] });
      const collider = world.createCollider(desc, body);
      colliderOf[i] = collider; ownerOfCollider.set(collider.handle, i); clusterOf[i] = cluster;
    }
    clusters.add(cluster);
    dynamicCount += members.length;
    return cluster;
  }

  function memberWorld(i: number) {
    const col = colliderOf[i]!;
    const t = col.translation(), r = col.rotation();
    return { p: [t.x, t.y, t.z], q: [r.x, r.y, r.z, r.w] };
  }

  /** Connected components over intact bonds among `members`. */
  function components(members: number[]): number[][] {
    const set = new Set(members), seen = new Set<number>(), out: number[][] = [];
    for (const start of members) {
      if (seen.has(start)) continue;
      const comp: number[] = [], stack = [start];
      seen.add(start);
      while (stack.length) {
        const i = stack.pop()!;
        comp.push(i);
        for (const b of bondsOf[i]) {
          if (b.broken || b.b < 0) continue;
          const o = b.a === i ? b.b : b.a;
          if (set.has(o) && !seen.has(o)) { seen.add(o); stack.push(o); }
        }
      }
      out.push(comp);
    }
    return out;
  }

  /** After bonds break: release members cut off from the ground and split broken clusters. */
  function settleTopology() {
    if (!pending.changed) return;
    pending.changed = false;
    // Grounded: reachable from intact ground bonds over intact bonds between standing members.
    const grounded = new Uint8Array(n), stack: number[] = [];
    for (const b of bonds) if (b.b < 0 && !b.broken && standing[b.a] && !grounded[b.a]) { grounded[b.a] = 1; stack.push(b.a); }
    while (stack.length) {
      const i = stack.pop()!;
      for (const b of bondsOf[i]) {
        if (b.broken || b.b < 0) continue;
        const o = b.a === i ? b.b : b.a;
        if (standing[o] && !grounded[o]) { grounded[o] = 1; stack.push(o); }
      }
    }
    const freed: number[] = [];
    for (let i = 0; i < n; i++) if (standing[i] && !grounded[i]) freed.push(i);
    if (freed.length) {
      if (dynamicCount === 0) syncKinematic(true);
      const poses = new Map<number, { p: number[]; q: number[]; v: number[] }>();
      for (const i of freed) {
        const pose = standingPose(i);
        poses.set(i, { p: pose.position, q: pose.rotation, v: standingVelocity(i) });
      }
      for (const comp of components(freed)) {
        let wx = 0, wy = 0, m = 0;
        for (const i of comp) { const j = level[i]; if (j < active) { wx += massReal[i] * velX[j]; wy += massReal[i] * velY[j]; } m += massReal[i]; }
        const w = [-(wy / m) * lambda, (wx / m) * lambda, 0];
        for (const i of comp) {
          standing[i] = 0;
          release[i + 1] = time;
          ownerOfCollider.delete(colliderOf[i]!.handle);
          world.removeRigidBody(kin[i]!); kin[i] = null; colliderOf[i] = null;
          // Bonds to members still standing are gone by definition.
          for (const b of bondsOf[i]) if (!b.broken && (b.b < 0 || standing[b.a === i ? b.b : b.a])) b.broken = true;
        }
        makeCluster(comp, poses, w);
      }
      rebuildChain();
    }
    // Split clusters whose internal bonds broke.
    for (const cluster of [...clusters]) {
      if (cluster.members.length < 2) continue;
      const comps = components(cluster.members);
      if (comps.length < 2) continue;
      splitCluster(cluster, comps);
    }
  }

  function splitCluster(cluster: Cluster, comps: number[][], keepVelocity?: { lin: number[]; ang: number[]; members: Set<number> }) {
    const body = cluster.body;
    const v = body.linvel(), w = body.angvel(), c = body.translation();
    const poses = new Map<number, { p: number[]; q: number[]; v: number[] }>();
    for (const i of cluster.members) {
      const pose = memberWorld(i);
      const lin = keepVelocity && keepVelocity.members.has(i) ? keepVelocity.lin : [v.x, v.y, v.z];
      const ang = keepVelocity && keepVelocity.members.has(i) ? keepVelocity.ang : [w.x, w.y, w.z];
      const r = [pose.p[0] - c.x, pose.p[1] - c.y, pose.p[2] - c.z];
      poses.set(i, { ...pose, v: [lin[0] + ang[1] * r[2] - ang[2] * r[1], lin[1] + ang[2] * r[0] - ang[0] * r[2], lin[2] + ang[0] * r[1] - ang[1] * r[0]] });
    }
    for (const i of cluster.members) { ownerOfCollider.delete(colliderOf[i]!.handle); colliderOf[i] = null; clusterOf[i] = null; }
    world.removeRigidBody(body);
    clusters.delete(cluster);
    dynamicCount -= cluster.members.length;
    for (const comp of comps) {
      const ang = keepVelocity && keepVelocity.members.has(comp[0]) ? keepVelocity.ang : [w.x, w.y, w.z];
      makeCluster(comp, poses, ang);
    }
  }

  /** Contact deceleration of bonded clusters: break the layer behind the contact when bonds cannot carry it. */
  function checkImpacts() {
    for (const cluster of [...clusters]) {
      const body = cluster.body;
      if (body.isSleeping()) continue;
      const v = body.linvel(), w = body.angvel();
      const gv = world.gravity;
      const dv = [v.x - cluster.prevLin[0] - gv.x * sub, v.y - cluster.prevLin[1] - gv.y * sub, v.z - cluster.prevLin[2] - gv.z * sub];
      const aG = Math.hypot(dv[0], dv[1], dv[2]) / sub / gravity;
      const prevLin = cluster.prevLin, prevAng = cluster.prevAng;
      cluster.prevLin = [v.x, v.y, v.z]; cluster.prevAng = [w.x, w.y, w.z];
      if (cluster.members.length < 2 || aG < tune.impactThresholdG) continue;
      const dyn = aG - 1;
      const F = cluster.massReal * dyn * G;
      const memberSet = new Set(cluster.members);
      const contact = new Set<number>(), struck = new Set<number>();
      for (const i of cluster.members) {
        const col = colliderOf[i]!;
        world.contactPairsWith(col, (other) => {
          const o = ownerOfCollider.get(other.handle);
          if (o !== undefined && memberSet.has(o)) return;
          world.contactPair(col, other, (manifold) => {
            if (manifold.numContacts() > 0) { contact.add(i); if (o !== undefined && standing[o]) struck.add(o); }
          });
        });
      }
      if (!contact.size) continue;
      // The standing stump takes the same force through the bonds under the struck members.
      if (struck.size) crushStanding(struck, F);
      const layer = cluster.members.flatMap((i) => contact.has(i) ? bondsOf[i].filter((b) => !b.broken && b.b >= 0 && memberSet.has(b.a === i ? b.b : b.a) && !(contact.has(b.a) && contact.has(b.b))) : []);
      const area = layer.reduce((s, b) => s + b.area, 0);
      if (!layer.length || area <= 0) continue;
      const eps = F / (E * area);
      let broke = 0;
      for (const b of layer) {
        if (b.law === Law.Steel) {
          const s = bondLaw.steel(eps, b.plastic, b.accumulated, b, b.weak);
          b.plastic = s.plastic; b.accumulated = s.accumulated;
          if (s.fractured && breakBond(b, 'impact: steel fractures')) broke += 1;
        } else if (eps >= b.eps_t * b.weak && breakBond(b, 'impact: bond breaks')) broke += 1;
      }
      if (!broke) continue;
      pending.changed = false;
      const comps = components(cluster.members);
      if (comps.length < 2) continue;
      // The part behind the broken layer only felt what the bonds could pass on.
      const cap = layer.reduce((s, b) => s + (b.law === Law.Steel ? b.eps_y : b.eps_t) * b.weak * E * b.area, 0);
      const keep = Math.min(1, cap / Math.max(F, 1e-9));
      const lin = [0, 1, 2].map((k) => prevLin[k] + ([v.x, v.y, v.z][k] - prevLin[k]) * keep);
      lin[2] -= gravity * sub * (1 - keep);
      const ang = [0, 1, 2].map((k) => prevAng[k] + ([w.x, w.y, w.z][k] - prevAng[k]) * keep);
      const rest_ = new Set(comps.filter((comp) => !comp.some((i) => contact.has(i))).flat());
      splitCluster(cluster, comps, { lin, ang, members: rest_ });
    }
  }

  function crushStanding(struck: Set<number>, F: number) {
    const layer: Bond[] = [];
    for (const i of struck) for (const b of bondsOf[i]) {
      if (b.broken) continue;
      const o = b.a === i ? b.b : b.a;
      if (o >= 0 && struck.has(o)) continue;
      layer.push(b);
    }
    const area = layer.reduce((s, b) => s + b.area, 0);
    if (!layer.length || area <= 0) return;
    const eps = F / (E * area);
    for (const b of layer) {
      if (b.law === Law.Steel) {
        const s = bondLaw.steel(eps, b.plastic, b.accumulated, b, b.weak);
        b.plastic = s.plastic; b.accumulated = s.accumulated;
        if (s.fractured) breakBond(b, 'crushed: steel fractures');
      } else if (eps >= b.eps_t * b.weak) breakBond(b, 'crushed: bond breaks');
    }
  }

  const groundRestTolerance = 0.05; // metres a landed cluster may sit in the ground slab
  function limitDebris() {
    const upCap = tune.upwardCap * toScene, upNear = tune.upwardCapNearGround * toScene;
    for (const cluster of clusters) {
      const body = cluster.body;
      if (body.isSleeping()) continue;
      const t = body.translation();
      const v = body.linvel(), w = body.angvel();
      if (!Number.isFinite(t.x + t.y + t.z + v.x + v.y + v.z) || Math.abs(t.x) > slab || Math.abs(t.y) > slab || t.z < -height) {
        body.setLinvel({ x: 0, y: 0, z: 0 }, false); body.setAngvel({ x: 0, y: 0, z: 0 }, false); body.setGravityScale(0, false);
        if (!Number.isFinite(t.x + t.y + t.z)) body.setTranslation({ x: 0, y: 0, z: -height }, false);
        for (const i of cluster.members) parked[i] = 1;
        continue;
      }
      let vx = v.x, vy = v.y, vz = v.z;
      // The ground is rigid: a heavy section that lands hard is pushed back out at once rather
      // than left to depenetrate under the upward-speed cap below (which reads as sinking).
      let lowest = Infinity;
      for (const i of cluster.members) {
        const { p, q: [x, y, z, qw] } = memberWorld(i);
        const reach = Math.abs(2 * (x * z - y * qw)) * half[i][0] + Math.abs(2 * (y * z + x * qw)) * half[i][1]
          + Math.abs(1 - 2 * (x * x + y * y)) * half[i][2];
        lowest = Math.min(lowest, p[2] - reach);
      }
      if (lowest * mpu < -groundRestTolerance) {
        body.setTranslation({ x: t.x, y: t.y, z: t.z - lowest }, true);
        if (vz < 0) vz = 0;
      }
      const near = t.z < 0.08 * height;
      const cap = near ? upNear : upCap;
      if (vz > cap) vz = cap;
      const s = Math.hypot(vx, vy, vz);
      if (s > maxLinear) { vx *= maxLinear / s; vy *= maxLinear / s; vz *= maxLinear / s; }
      if (vx !== v.x || vy !== v.y || vz !== v.z) body.setLinvel({ x: vx, y: vy, z: vz }, true);
      const sw = Math.hypot(w.x, w.y, w.z);
      if (sw > maxAngular) body.setAngvel({ x: w.x * maxAngular / sw, y: w.y * maxAngular / sw, z: w.z * maxAngular / sw }, true);
    }
  }

  // ---------------------------------------------------------------- drive
  function measurePga() {
    const dt = 1 / 240;
    let peak = 1e-9, prev = groundMotion(-dt, 1), here = groundMotion(0, 1);
    for (let t = 0; t < 4.8; t += dt) {
      const next = groundMotion(t + dt, 1);
      const ax = (next[0] - 2 * here[0] + prev[0]) / (dt * dt), ay = (next[1] - 2 * here[1] + prev[1]) / (dt * dt);
      peak = Math.max(peak, Math.hypot(ax, ay) * height / gravity);
      prev = here; here = next;
    }
    return peak;
  }
  const proxyPga = measurePga();
  /**
   * The offline DEM's ground record, in real metres and seconds: the playground proxy's
   * high-frequency shape scaled to the scenario PGA, plus the long-period sway of great
   * earthquakes (0.25 m at 4.4 rad/s, 0.10 m at 6.9 rad/s, times excess/2) and a vertical
   * component at 0.6 x PGA. Same envelope and window as quakeProxy.ground().
   */
  const record = (() => {
    let key = -1, hfScale = 1, vScalePeak = 1, lpa = 0, window = 1;
    const env = (t: number) => t > 0 && t < window ? Math.sin(Math.PI * t / window) ** 2 : 0;
    const hf = (t: number) => [env(t) * (0.005 * Math.sin(14 * t) + 0.0015 * Math.sin(23 * t)), env(t) * 0.0028 * Math.sin(16 * t)];
    const vz = (t: number) => env(t) * (0.0010 * Math.sin(25 * t) + 0.0006 * Math.sin(33 * t + 1.3));
    const h = 1e-3;
    const acc = (f: (t: number) => number, t: number) => (f(t + h) - 2 * f(t) + f(t - h)) / (h * h);
    function prepare(s: number) {
      if (key === s) return;
      key = s; window = shakingWindow(s); lpa = magnitudeExcess(s) / 2;
      let peakH = 1e-12, peakV = 1e-12;
      for (let t = 0; t < window; t += 1 / 600) {
        peakH = Math.max(peakH, Math.hypot(acc((u) => hf(u)[0], t), acc((u) => hf(u)[1], t)));
        peakV = Math.max(peakV, Math.abs(acc(vz, t)));
      }
      const pga = 0.155023 * s * G;
      hfScale = pga / peakH; vScalePeak = tune.verticalRatio * pga / peakV;
    }
    return (t: number, s: number): [number, number, number] => {
      if (s <= 0 || t <= 0 || t >= window && key === s) return [0, 0, 0];
      prepare(s);
      const ux = (u: number) => hfScale * hf(u)[0] + env(u) * lpa * 0.25 * Math.sin(4.4 * u);
      const uy = (u: number) => hfScale * hf(u)[1] + env(u) * lpa * 0.10 * Math.sin(6.9 * u + 0.7);
      return [acc(ux, t), acc(uy, t), vScalePeak * acc(vz, t)];
    };
  })();

  function runSubsteps(maxSubsteps: number, timeBudgetMs: number): number {
    const started = performance.now();
    const budget = Number.isFinite(timeBudgetMs) ? Math.max(0, timeBudgetMs) : Infinity;
    const cap = Math.max(0, Math.min(Math.floor(maxSubsteps), 120 * 60));
    let guard = 0, chainMs = 0, rapierMs = 0;
    while (leftover >= sub - 1e-12 && guard < cap) {
      if (performance.now() - started > budget) break;
      leftover -= sub;
      time += sub;
      extQX.fill(0); extQY.fill(0); extFX.fill(0); extFY.fill(0);
      loadHook?.(sub);
      if (hydroLoads) foldHydro();
      const c0 = performance.now();
      if (drive === 'quake') {
        hereGround = groundMotion(time, strength);
        const scenario = underSiteAccelerationG(time, strength);
        const [ax, ay, az] = scenario ? [G * scenario[0], G * scenario[1], 0] : record(time * lambda, strength);
        groundAccel = [ax, ay];
        vScale = 1 + az / G;
      } else {
        vScale = 1;
        hereGround = [0, 0]; groundAccel = [0, 0];
      }
      chainSubsteps(groundAccel[0], groundAccel[1]);
      checkBonds(groundAccel[0], groundAccel[1]);
      strikeGround();
      settleTopology();
      const c1 = performance.now();
      chainMs += c1 - c0;
      if (dynamicCount > 0) {
        // Rapier runs in the ground's frame: the record's acceleration enters as a pseudo-gravity
        // (the visual ground offset of quakeProxy.ground() is added only to reported poses).
        world.gravity = { x: -gravity * groundAccel[0] / G, y: -gravity * groundAccel[1] / G, z: -gravity * vScale };
        syncKinematic(false);
        world.step();
        checkImpacts();
        settleTopology();
        limitDebris();
      }
      rapierMs += performance.now() - c1;
      if (meteorPlan) {
        const plowed = stepMeteorPlow(assembly, meteorPlan, time, {
          breakJoints: (ids) => {
            const broken = ids.filter((id) => { const b = bondById.get(id); return !!b && breakBond(b, 'meteor'); });
            if (broken.length) settleTopology();
            return broken;
          },
        });
        if (plowed?.broken.length && firstBreak === Infinity) firstBreak = time;
      }
      updateStress();
      guard += 1;
    }
    lastSubsteps = guard;
    lastStepMs = performance.now() - started;
    lastChainMs = chainMs; lastRapierMs = rapierMs;
    return guard;
  }

  function foldHydro() {
    for (const [id, load] of hydroLoads!) {
      const i = partIndex.get(id);
      if (i === undefined || !standing[i]) continue;
      const j = level[i];
      if (j >= active) continue;
      const fx = load.drag[0] * massReal[i] * G, fy = load.drag[1] * massReal[i] * G;
      const z = load.centerZ * mpu - base[j];
      for (let a = 0; a <= j; a++) { const d = a < j ? linkH[a] : z; extQX[a] += fx * d; extQY[a] += fy * d; }
      if (rackOn) { const sh = rackShape(j, load.centerZ * mpu); extQX[active] += fx * sh; extQY[active] += fy * sh; }
      extFX[j] += fx; extFY[j] += fy;
    }
  }

  function updateStress() {
    stress.fill(0);
    for (const b of bonds) {
      const v = Math.min(b.broken ? 1 : b.demand, 1.5);
      if (!(v > 0)) continue;
      if (v > stress[b.a + 1]) stress[b.a + 1] = v;
      if (b.b >= 0 && v > stress[b.b + 1]) stress[b.b + 1] = v;
    }
  }

  function impulseToChain(i: number, impulse: { x: number; y: number; z: number }) {
    // Scene impulse -> real N s, then a generalized impulse on the links below the member.
    const s = sceneToRealMass * mpu / lambda;
    const ix = impulse.x * s, iy = impulse.y * s;
    const j = level[i];
    if (j >= active) return;
    const z = rest[i][2] * mpu - base[j];
    const La = active, nq = nQ;
    const qx = new Float64Array(nq), qy = new Float64Array(nq);
    for (let a = 0; a <= j; a++) { const d = a < j ? linkH[a] : z; qx[a] = ix * d; qy[a] = iy * d; }
    if (rackOn) { const sh = rackShape(j, rest[i][2] * mpu); qx[La] = ix * sh; qy[La] = iy * sh; }
    const Minv = invert(M, nq);
    for (let a = 0; a < nq; a++) {
      let dx = 0, dy = 0;
      for (let b = 0; b < nq; b++) { dx += Minv[a * nq + b] * qx[b]; dy += Minv[a * nq + b] * qy[b]; }
      velX[a] += dx; velY[a] += dy;
    }
  }

  // ---------------------------------------------------------------- facade for flood / meteor
  const bodyIds = parts.map((part) => part.id);
  function bodyState(i: number): BodyState {
    const [gx, gy] = drive === 'quake' ? hereGroundScene() : [0, 0];
    if (standing[i]) {
      const pose = standingPose(i);
      return { id: parts[i].id, position: [pose.position[0] + gx, pose.position[1] + gy, pose.position[2]], rotation: pose.rotation };
    }
    const pose = memberWorld(i);
    return { id: parts[i].id, position: [pose.p[0] + gx, pose.p[1] + gy, pose.p[2]], rotation: pose.q as [number, number, number, number] };
  }
  function jointState(b: Bond): JointState {
    return { id: b.id, bodyA: parts[b.a].id, bodyB: b.b < 0 ? GROUND : parts[b.b].id, intact: !b.broken, separation: 0, angle: 0,
      breakSeparation: 1, breakAngle: 1, hinged: b.law === Law.Steel && b.yielded && !b.broken };
  }
  const assembly = {
    getBodies(): BodyState[] { return parts.map((_p, i) => bodyState(i)); },
    getBody(id: string): BodyState { return bodyState(partIndex.get(id)!); },
    bodyVelocity(id: string): [number, number, number] {
      const i = partIndex.get(id)!;
      if (standing[i]) return standingVelocity(i);
      const body = clusterOf[i]!.body, v = body.linvel(), w = body.angvel(), c = body.translation(), p = memberWorld(i).p;
      const r = [p[0] - c.x, p[1] - c.y, p[2] - c.z];
      return [v.x + w.y * r[2] - w.z * r[1], v.y + w.z * r[0] - w.x * r[2], v.z + w.x * r[1] - w.y * r[0]];
    },
    isBodyDynamic(id: string) { const i = partIndex.get(id); return i !== undefined && !standing[i] && !parked[i]; },
    bodyHalfExtents(id: string) { return half[partIndex.get(id)!]; },
    bodyMass(id: string) { return sceneMass[partIndex.get(id)!]; },
    applyImpulse(id: string, impulse: { x: number; y: number; z: number }, point?: { x: number; y: number; z: number }) {
      const i = partIndex.get(id);
      if (i === undefined) return;
      if (standing[i]) { impulseToChain(i, impulse); return; }
      const body = clusterOf[i]!.body;
      const at = point ?? (() => { const p = memberWorld(i).p; return { x: p[0], y: p[1], z: p[2] }; })();
      body.applyImpulseAtPoint(impulse, at, true);
    },
    getJoints(): JointState[] { return bonds.map(jointState); },
    breakJoint(id: string) {
      const b = bondById.get(id);
      return !!b && breakBond(b, 'released');
    },
    activateBody(id: string) { const i = partIndex.get(id); return i !== undefined && !standing[i]; },
    clampMotion(maxL: number, maxA: number, _minZ?: number) {
      let touched = 0;
      for (const cluster of clusters) {
        const v = cluster.body.linvel(), w = cluster.body.angvel();
        const s = Math.hypot(v.x, v.y, v.z), sw = Math.hypot(w.x, w.y, w.z);
        if (s > maxL) { cluster.body.setLinvel({ x: v.x * maxL / s, y: v.y * maxL / s, z: v.z * maxL / s }, true); touched += 1; }
        if (sw > maxA) { cluster.body.setAngvel({ x: w.x * maxA / sw, y: w.y * maxA / sw, z: w.z * maxA / sw }, true); touched += 1; }
      }
      return touched;
    },
    dampenGroundBounce() { limitDebris(); return 0; },
  };

  // ---------------------------------------------------------------- public
  const layout = { chunks, height, metersPerUnit: mpu, groundTop };
  const sim = {
    kind: 'structural' as const,
    model: 'bonded-tower' as const,
    layout,
    json,
    gravity,
    get time() { return time; },
    get groundMotionScale() { return groundMotionScale(); },
    get firstBreak() { return firstBreak; },
    get lastStepMs() { return lastStepMs; },
    get lastSubsteps() { return lastSubsteps; },
    get breakLog() { return breakLog; },
    get events() { return events; },
    get chunkCount() { return chunks.length; },
    get stress() { return stress; },
    get release() { return release; },
    get groundDisplacement(): [number, number] { return drive === 'quake' ? hereGroundScene() : [0, 0]; },
    get strainLimit() { return 1; },
    assembly,
    bodyIds,
    hydroMaterial: { bodyDensity: meanDensityReal, friction: 0.6, cohesion: 0.3 } as HydroMaterial,
    densityOf(id: string) { const i = partIndex.get(id); return i === undefined ? meanDensityReal : massReal[i] / (volume[i] * mpu ** 3); },
    setLoadHook(hook: ((dt: number) => void) | null) { loadHook = hook; },
    /** Kinematic colliders beside the tower (physics frame); null removes them. */
    setObstacles(list: readonly ObstacleSpec[] | null) {
      if (world) for (const body of obstacleBodies) world.removeRigidBody(body);
      obstacles = list ? list.map((spec) => ({ ...spec })) : [];
      obstacleBodies = world ? obstacles.map(createObstacle) : [];
    },
    /** Moves obstacle `index`; it sweeps through debris only while Rapier is stepping. */
    poseObstacle(index: number, position: readonly [number, number, number], rotation: readonly [number, number, number, number]) {
      const body = obstacleBodies[index], spec = obstacles[index];
      if (!body || !spec) return;
      spec.position = position; spec.rotation = rotation;
      const t = { x: position[0], y: position[1], z: position[2] }, r = { x: rotation[0], y: rotation[1], z: rotation[2], w: rotation[3] };
      if (dynamicCount === 0) { body.setTranslation(t, false); body.setRotation(r, false); }
      body.setNextKinematicTranslation(t); body.setNextKinematicRotation(r);
    },
    setHydroLoads(loads: Map<string, HydroLoad> | null) { hydroLoads = loads; },
    setStrength(value: number) { strength = Number.isFinite(value) ? Math.max(0, value) : sliderStrength(); },
    /** Diagnostics for tests and the docs. */
    stats() {
      const intact = bonds.filter((b) => !b.broken).length;
      const yielded = bonds.filter((b) => b.yielded).length;
      let standingCount = 0;
      for (let i = 0; i < n; i++) standingCount += standing[i];
      return {
        bodies: n, bonds: bonds.length, fibers: fibers.reduce((s, f) => s + f.length, 0), links: L, activeLinks: active,
        brokenBonds: bonds.length - intact, brokenPct: 100 * (bonds.length - intact) / bonds.length, yieldedSteel: yielded,
        standing: standingCount, released: n - standingCount, clusters: clusters.size, substepsPerStep: nSub,
        fundamentalPeriodS: 2 * Math.PI / fundamental, chainMs: lastChainMs, rapierMs: lastRapierMs, rocking: rockingSeen,
        pgaScale,
        rack: rack ? { on: rackOn, broken: rackBroken, accumOverFracture: +(rackAccum / rack.fractureDisp).toFixed(3), demand: +rackDemand.toFixed(2), periodS: +(2 * Math.PI / Math.sqrt(rack.k / Math.max(rackWeight / G, 1))).toFixed(2), yieldDispMm: +(rack.yieldDisp * 1e3).toFixed(2), fractureDispMm: +(rack.fractureDisp * 1e3).toFixed(1) } : null,
        debug: { K0: [...K0].map((v) => +v.toExponential(2)), fibers: fibers.map((f) => f.length), linkH: [...linkH].map((v) => +v.toFixed(2)), linkMass: [...linkMass].map((v) => Math.round(v / 1000)), base: [...base].map((v) => +v.toFixed(1)) },
      };
    },
    /** Per-interface peak demand of the steel and mortar fibers (diagnostics). */
    interfaceDemand() {
      return fibers.map((list) => {
        let steel = 0, mortar = 0, plastic = 0;
        for (const f of list) {
          if (f.law === Law.Steel) { steel = Math.max(steel, f.demand); plastic = Math.max(plastic, f.accumulated / f.eps_u); }
          else mortar = Math.max(mortar, f.broken ? 1 : f.demand);
        }
        return [+steel.toFixed(2), +plastic.toFixed(2), +mortar.toFixed(2)];
      });
    },
    /** Top of the standing tower and its lean (real metres), from the chain. */
    standingTop() {
      let top = 0, lean = 0;
      for (let i = 0; i < n; i++) if (standing[i]) {
        const p = standingPose(i).position;
        if (p[2] + half[i][2] > top) top = p[2] + half[i][2];
      }
      let ux = 0, uy = 0;
      for (let a = 0; a < active; a++) { ux += linkH[a] * Math.sin(phiX[a]); uy += linkH[a] * Math.sin(phiY[a]); }
      lean = Math.hypot(ux, uy);
      return { topM: top * mpu, leanM: lean, fraction: top / height };
    },
    isStanding(id: string) { const i = partIndex.get(id); return i !== undefined && !!standing[i]; },
    start(nextStrength?: number) {
      drive = 'quake';
      time = 0; firstBreak = Infinity; lastStepMs = 0; lastSubsteps = 0; leftover = 0; lastTarget = 0; rockingSeen = 0;
      meteorPlan = null;
      standing.fill(1); parked.fill(0);
      rackBroken = false; rackOn = false; rackPlastic[0] = rackPlastic[1] = 0; rackAccum = 0; rackDemand = 0;
      stress.fill(0); release.fill(Infinity);
      breakLog.length = 0; events.length = 0;
      for (const b of bonds) { b.broken = false; b.plastic = 0; b.accumulated = 0; b.yielded = false; b.demand = 0; }
      phiX.fill(0); phiY.fill(0); velX.fill(0); velY.fill(0); accX.fill(0); accY.fill(0); delta0.fill(0);
      pending.changed = false;
      if (nextStrength !== undefined) sim.setStrength(nextStrength);
      else if (options.strength === undefined) sim.setStrength(sliderStrength());
      pgaScale = REFERENCE_PGA / proxyPga;
      buildWorld();
      rebuildChain();
      hereGround = groundMotion(0, strength);
    },
    step(dt: number, limits?: QuakeStepLimits) {
      leftover += Number.isFinite(dt) ? Math.max(0, dt) : 0;
      runSubsteps(limits?.maxSubsteps ?? quakeFrameLimits.maxSubsteps, limits?.timeBudgetMs ?? quakeFrameLimits.timeBudgetMs);
      if (leftover > sub) leftover = 0;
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
      const defaultCap = Math.min(Math.ceil(leftover / sub) + 2, 120 * 60);
      runSubsteps(limits?.maxSubsteps ?? defaultCap, limits?.timeBudgetMs ?? Infinity);
      // A slow tab (frames up to 0.25 s apart) that falls behind plays in slow motion: skipping the
      // unsimulated remainder every frame stole physics time from the falling debris, so on a slow
      // browser the released top hung in mid-air. A real stall (one long gap) is still dropped, and
      // the per-call cap bounds the work either way, so lag cannot snowball.
      const stall = target - lastTarget > 0.25;
      lastTarget = target;
      if (limits && time < target - 1e-12) { if (stall) time = target; leftover = 0; }
    },
    poses(): BodyState[] {
      const [gx, gy] = sim.groundDisplacement;
      const out: BodyState[] = [{ id: STATIC_ID, position: [gx, gy, 0], rotation: [0, 0, 0, 1] }];
      for (let i = 0; i < n; i++) {
        const s = bodyState(i);
        out.push({ id: s.id, position: [s.position[0], s.position[1], s.position[2] + groundTop], rotation: s.rotation });
      }
      return out;
    },
    pose(id: string): BodyState {
      const s = bodyState(partIndex.get(id)!);
      return { id, position: [s.position[0], s.position[1], s.position[2] + groundTop], rotation: s.rotation };
    },
    joints() { return assembly.getJoints(); },
    jointsIntact(): number { return bonds.filter((b) => !b.broken).length; },
    hingedCount(): number { return bonds.filter((b) => b.law === Law.Steel && b.yielded && !b.broken).length; },
    releaseForCell(_cell: number): { time: number; supportLost: boolean } {
      return { time: Number.isFinite(firstBreak) ? firstBreak : Infinity, supportLost: false };
    },
    setDrive(next: PhysicsDrive) {
      drive = next;
      if (drive === 'still') { hereGround = [0, 0]; }
    },
    centerOfMass(): [number, number, number] {
      const c = centerOfMass(parts.map((_p, i) => ({ mass: sceneMass[i], position: bodyState(i).position })));
      return [c[0], c[1], c[2] + groundTop];
    },
    applyMeteorStrike() {
      const xs = parts.map((part) => Math.abs(0.5 * (part.min[0] + part.max[0]) - options.base[0]));
      const ys = parts.map((part) => Math.abs(0.5 * (part.min[1] + part.max[1]) - options.base[1]));
      const plan = planMeteorStrike(assembly, { height, halfWidth: Math.max(0.05, ...xs), halfDepth: Math.max(0.05, ...ys), gravity });
      meteorPlan = plan;
      const result = applyMeteorImpact(assembly, plan, {
        breakJoints: (ids) => {
          const broken = ids.filter((id) => { const b = bondById.get(id); return !!b && breakBond(b, 'meteor'); });
          settleTopology();
          return broken;
        },
      });
      if (result.broken.length && firstBreak === Infinity) firstBreak = time;
      return result;
    },
    dispose() { world?.free(); },
  };
  sim.start(options.strength);
  return sim;
}

export type BondedTowerSim = Awaited<ReturnType<typeof createBondedTowerSim>>;
