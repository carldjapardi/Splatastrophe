import { createBreakableAssembly, GROUND_ID, type BodyState } from '../physics';
import { fiberStrain, grid as defaultGrid, ground as groundMotion, quakeGravityPerHeight, quakeSupportStep, scenarioPga } from './quakeProxy';
import type { LandmarkMotionSpec } from './catalog';
import type { HydroLoad, HydroMaterial } from './floodPhysics';
import {
  applyMeteorImpact, assemblyCenterOfMass, meteorGroundRestitution,
  planMeteorStrike, stepMeteorPlow, type MeteorPlan, type PhysicsDrive,
} from './meteorStrike';

export const quakeGrid = defaultGrid;
/** Merge 2×2×2 cells so a 12×6×7 grid becomes 72 chunks, in the 30–80 range. */
export const chunkGroup = { x: 2, y: 2, z: 2 };

const frequency = 2.25, damping = 0.05;
const omega = 2 * Math.PI * frequency;
const referencePga = 0.155023; // BSSA14 median at Mw 6.5 in quakeProxy.ts
const strainLimit = 0.012;

/** Illustrative masonry in scene units. Landmarks are typically ~1 unit tall. */
export const quakeMaterial = {
  density: 600,
  gravityFromHeight: (height: number) => quakeGravityPerHeight * height,
  strainLimit,
  unsupportedDelay: 0.12,
  /** Assumed out-of-plumb as a fraction of COM height, for residual stability. */
  slendernessImperfection: 0.05,
  breakAngle: 0.45,
  linearDamping: 0.08,
  angularDamping: 0.35,
  friction: 0.85,
  restitution: 0.05,
  fixedTimestep: quakeSupportStep,
};

/** Caps a single animation-frame catch-up so a tab stall cannot freeze the tab. */
export const quakeFrameLimits = {
  maxSubsteps: 8,
  timeBudgetMs: 10,
} as const;

export interface QuakeStepLimits {
  maxSubsteps?: number;
  timeBudgetMs?: number;
}

/** Hard cap when catching up to a target time with no caller-supplied budget. */
const MAX_CATCH_UP_SUBSTEPS = 120 * 60;

export interface ChunkSpec {
  id: string;
  index: number;
  /** Inclusive cell ranges in the un-merged grid. */
  x0: number; x1: number;
  y0: number; y1: number;
  z0: number; z1: number;
  /** Rest-pose center in landmark space (origin at the motion base). */
  pivot: [number, number, number];
  halfExtents: [number, number, number];
  /** Normalized fiber coordinates of the chunk center, in [-1,1] × [0,1]. */
  fiber: [number, number, number];
}

export interface LandmarkQuakeLayout {
  height: number;
  halfWidth: number;
  halfDepth: number;
  cells: { x: number; y: number; z: number };
  cell: [number, number, number];
  chunks: ChunkSpec[];
  cellToChunk: Uint16Array;
  /** Neighbor joints first, then base-to-ground joints. */
  joints: { id: string; bodyA: string; bodyB: string; anchorA: [number, number, number]; anchorB: [number, number, number]; kind: 'stack' | 'side' | 'ground'; fiber: [number, number, number]; area: number; lever: number }[];
}

export function planLandmarkChunks(
  halfWidth: number,
  halfDepth: number,
  height: number,
  cells = quakeGrid,
  group = chunkGroup,
): LandmarkQuakeLayout {
  const cell: [number, number, number] = [2 * halfWidth / cells.x, 2 * halfDepth / cells.y, height / cells.z];
  const gx = Math.ceil(cells.x / group.x);
  const gy = Math.ceil(cells.y / group.y);
  const gz = Math.ceil(cells.z / group.z);
  const chunks: ChunkSpec[] = [];
  const cellToChunk = new Uint16Array(cells.x * cells.y * cells.z);
  const at = (x: number, y: number, z: number) => (z * cells.y + y) * cells.x + x;

  for (let cz = 0; cz < gz; cz++) {
    for (let cy = 0; cy < gy; cy++) {
      for (let cx = 0; cx < gx; cx++) {
        const x0 = cx * group.x, x1 = Math.min(cells.x, x0 + group.x) - 1;
        const y0 = cy * group.y, y1 = Math.min(cells.y, y0 + group.y) - 1;
        const z0 = cz * group.z, z1 = Math.min(cells.z, z0 + group.z) - 1;
        const minX = x0 * cell[0] - halfWidth;
        const maxX = (x1 + 1) * cell[0] - halfWidth;
        const minY = y0 * cell[1] - halfDepth;
        const maxY = (y1 + 1) * cell[1] - halfDepth;
        const minZ = z0 * cell[2];
        const maxZ = (z1 + 1) * cell[2];
        const pivot: [number, number, number] = [
          0.5 * (minX + maxX),
          0.5 * (minY + maxY),
          0.5 * (minZ + maxZ),
        ];
        const halfExtents: [number, number, number] = [
          0.5 * (maxX - minX),
          0.5 * (maxY - minY),
          0.5 * (maxZ - minZ),
        ];
        const index = chunks.length;
        const id = `c${cx}_${cy}_${cz}`;
        chunks.push({
          id, index, x0, x1, y0, y1, z0, z1, pivot, halfExtents,
          fiber: [pivot[0] / halfWidth, pivot[1] / halfDepth, pivot[2] / height],
        });
        for (let z = z0; z <= z1; z++) {
          for (let y = y0; y <= y1; y++) {
            for (let x = x0; x <= x1; x++) cellToChunk[at(x, y, z)] = index;
          }
        }
      }
    }
  }

  const groupOf = (chunk: ChunkSpec) => ({
    x: Math.floor(chunk.x0 / group.x),
    y: Math.floor(chunk.y0 / group.y),
    z: Math.floor(chunk.z0 / group.z),
  });
  const byGroup = new Map<string, ChunkSpec>();
  for (const chunk of chunks) {
    const g = groupOf(chunk);
    byGroup.set(`${g.x},${g.y},${g.z}`, chunk);
  }

  const joints: LandmarkQuakeLayout['joints'] = [];
  const mid = (a: number, b: number) => 0.5 * (a + b);
  for (const chunk of chunks) {
    const g = groupOf(chunk);
    const neighbors: { dx: number; dy: number; dz: number; kind: 'stack' | 'side' }[] = [
      { dx: 1, dy: 0, dz: 0, kind: 'side' },
      { dx: 0, dy: 1, dz: 0, kind: 'side' },
      { dx: 0, dy: 0, dz: 1, kind: 'stack' },
    ];
    for (const step of neighbors) {
      const other = byGroup.get(`${g.x + step.dx},${g.y + step.dy},${g.z + step.dz}`);
      if (!other) continue;
      const world: [number, number, number] = [
        mid(chunk.pivot[0] + (step.dx ? chunk.halfExtents[0] * Math.sign(other.pivot[0] - chunk.pivot[0]) : 0),
          other.pivot[0] + (step.dx ? other.halfExtents[0] * Math.sign(chunk.pivot[0] - other.pivot[0]) : 0)),
        mid(chunk.pivot[1] + (step.dy ? chunk.halfExtents[1] * Math.sign(other.pivot[1] - chunk.pivot[1]) : 0),
          other.pivot[1] + (step.dy ? other.halfExtents[1] * Math.sign(chunk.pivot[1] - other.pivot[1]) : 0)),
        mid(chunk.pivot[2] + (step.dz ? chunk.halfExtents[2] * Math.sign(other.pivot[2] - chunk.pivot[2]) : 0),
          other.pivot[2] + (step.dz ? other.halfExtents[2] * Math.sign(chunk.pivot[2] - other.pivot[2]) : 0)),
      ];
      // For axis-aligned neighbors the shared face is at the midpoint of the two pivots.
      if (step.dx) world[0] = mid(chunk.pivot[0] + chunk.halfExtents[0], other.pivot[0] - other.halfExtents[0]);
      if (step.dy) world[1] = mid(chunk.pivot[1] + chunk.halfExtents[1], other.pivot[1] - other.halfExtents[1]);
      if (step.dz) world[2] = mid(chunk.pivot[2] + chunk.halfExtents[2], other.pivot[2] - other.halfExtents[2]);
      const area = step.dz
        ? 4 * Math.min(chunk.halfExtents[0], other.halfExtents[0]) * Math.min(chunk.halfExtents[1], other.halfExtents[1])
        : step.dx
          ? 4 * Math.min(chunk.halfExtents[1], other.halfExtents[1]) * Math.min(chunk.halfExtents[2], other.halfExtents[2])
          : 4 * Math.min(chunk.halfExtents[0], other.halfExtents[0]) * Math.min(chunk.halfExtents[2], other.halfExtents[2]);
      const lever = step.dz
        ? Math.min(chunk.halfExtents[0], chunk.halfExtents[1], other.halfExtents[0], other.halfExtents[1])
        : step.dx
          ? Math.min(chunk.halfExtents[1], chunk.halfExtents[2], other.halfExtents[1], other.halfExtents[2])
          : Math.min(chunk.halfExtents[0], chunk.halfExtents[2], other.halfExtents[0], other.halfExtents[2]);
      joints.push({
        id: `${chunk.id}:${other.id}`,
        bodyA: chunk.id,
        bodyB: other.id,
        anchorA: [world[0] - chunk.pivot[0], world[1] - chunk.pivot[1], world[2] - chunk.pivot[2]],
        anchorB: [world[0] - other.pivot[0], world[1] - other.pivot[1], world[2] - other.pivot[2]],
        kind: step.kind,
        fiber: [world[0] / halfWidth, world[1] / halfDepth, world[2] / height],
        area: Math.max(area, 1e-8),
        lever: Math.max(lever, 1e-8),
      });
    }
    if (g.z !== 0) continue;
    const world: [number, number, number] = [chunk.pivot[0], chunk.pivot[1], 0];
    const area = 4 * chunk.halfExtents[0] * chunk.halfExtents[1];
    const lever = Math.min(chunk.halfExtents[0], chunk.halfExtents[1]);
    joints.push({
      id: `${chunk.id}:ground`,
      bodyA: chunk.id,
      bodyB: GROUND_ID,
      anchorA: [0, 0, -chunk.halfExtents[2]],
      anchorB: [world[0], world[1], ghzOf(height, halfWidth, halfDepth)],
      kind: 'ground',
      fiber: chunk.fiber,
      area: Math.max(area, 1e-8),
      lever: Math.max(lever, 1e-8),
    });
  }

  return { height, halfWidth, halfDepth, cells, cell, chunks, cellToChunk, joints };
}

function ghzOf(height: number, halfWidth: number, halfDepth: number) {
  return Math.max(0.25 * height, 0.15);
}

function groundHalfExtents(height: number, halfWidth: number, halfDepth: number): [number, number, number] {
  return [
    Math.max(8 * halfWidth, 4 * height, 2),
    Math.max(8 * halfDepth, 4 * height, 2),
    ghzOf(height, halfWidth, halfDepth),
  ];
}

function strengthScale(strength: number) {
  // Stronger scenarios lower the residual bond capacity slightly; demand
  // already scales with the ground motion.
  return 1 / Math.sqrt(Math.max(0.35, strength));
}

export function scenarioStrength(): number {
  return scenarioPga() / referencePga;
}

export interface LandmarkQuakeSimOptions {
  halfWidth: number;
  halfDepth: number;
  height: number;
  /** Ground-motion scale; defaults to the current playground magnitude. */
  strength?: number;
  cells?: { x: number; y: number; z: number };
  group?: { x: number; y: number; z: number };
  material?: Partial<typeof quakeMaterial>;
}

export async function createLandmarkQuakeSim(options: LandmarkQuakeSimOptions) {
  const height = Math.max(options.height, 0.001);
  const halfWidth = Math.max(options.halfWidth, 0.001);
  const halfDepth = Math.max(options.halfDepth, 0.001);
  const material = { ...quakeMaterial, ...options.material };
  const layout = planLandmarkChunks(halfWidth, halfDepth, height, options.cells, options.group);
  const gravity = material.gravityFromHeight(height);
  const groundHz = ghzOf(height, halfWidth, halfDepth);
  // Fix ground-joint anchors now that half-extents are known.
  for (const joint of layout.joints) {
    if (joint.kind !== 'ground') continue;
    joint.anchorB = [joint.anchorB[0], joint.anchorB[1], groundHz];
  }

  const characteristic = Math.max(
    Math.min(...layout.chunks.map((chunk) => Math.min(...chunk.halfExtents))),
    0.03 * Math.max(height, halfWidth, halfDepth),
  );
  const assembly = await createBreakableAssembly({
    gravity: [0, 0, -gravity],
    density: material.density,
    friction: material.friction,
    restitution: material.restitution,
    linearDamping: material.linearDamping,
    angularDamping: material.angularDamping,
    fixedTimestep: material.fixedTimestep,
    groundHalfExtents: groundHalfExtents(height, halfWidth, halfDepth),
    bodies: layout.chunks.map((chunk) => ({
      id: chunk.id,
      halfExtents: chunk.halfExtents,
      position: chunk.pivot,
    })),
    joints: layout.joints.map((joint) => ({
      id: joint.id,
      bodyA: joint.bodyA,
      bodyB: joint.bodyB,
      anchorA: joint.anchorA,
      anchorB: joint.anchorB,
      // Pose-error limits are generous; strain, moment, and stability
      // checks decide earthquake and gravity failures.
      breakSeparation: Math.max(0.35 * characteristic, 0.05 * height),
      breakAngle: material.breakAngle,
    })),
  });

  const release = new Float32Array(layout.cellToChunk.length).fill(Infinity);
  const supportLost = new Uint8Array(release.length);
  const hang = new Float32Array(layout.chunks.length);
  const stress = new Float32Array(layout.chunks.length);
  const kicked = new Uint8Array(layout.chunks.length);
  let time = 0;
  let firstBreak = Infinity;
  let meteorPlan: MeteorPlan | null = null;
  let lastStepMs = 0;
  let lastSubsteps = 0;
  let leftover = 0;
  let drive: PhysicsDrive = 'quake';
  let ux = 0, uy = 0, vx = 0, vy = 0;
  let prevGround = groundMotion(-material.fixedTimestep, 1);
  let hereGround = groundMotion(0, 1);
  let agx = 0, agy = 0;
  let strength = options.strength ?? scenarioStrength();
  const breakLog: string[] = [];
  const nudged = new Set<string>();
  // Tsunami loads (floodPhysics.ts): a per-substep hook plus the latest loads.
  let loadHook: ((dt: number) => void) | null = null;
  let hydroLoads: Map<string, HydroLoad> | null = null;
  function setStrength(value: number) {
    strength = Number.isFinite(value) ? Math.max(0, value) : scenarioStrength();
  }

  function advanceOscillator(dt: number) {
    const next = groundMotion(time + dt, strength);
    agx = (next[0] - 2 * hereGround[0] + prevGround[0]) / (dt * dt);
    agy = (next[1] - 2 * hereGround[1] + prevGround[1]) / (dt * dt);
    vx += dt * (-agx - 2 * damping * omega * vx - omega * omega * ux);
    vy += dt * (-agy - 2 * damping * omega * vy - omega * omega * uy);
    ux += vx * dt;
    uy += vy * dt;
    prevGround = hereGround;
    hereGround = next;
  }

  function markReleased(chunk: ChunkSpec, at: number, lostSupport: boolean) {
    if (at < firstBreak) firstBreak = at;
    for (let z = chunk.z0; z <= chunk.z1; z++) {
      for (let y = chunk.y0; y <= chunk.y1; y++) {
        for (let x = chunk.x0; x <= chunk.x1; x++) {
          const id = (z * layout.cells.y + y) * layout.cells.x + x;
          if (Number.isFinite(release[id])) continue;
          release[id] = at;
          if (lostSupport) supportLost[id] = 1;
        }
      }
    }
  }

  function components(intact: Map<string, boolean>) {
    const seen = new Set<string>();
    const groups: { ids: string[]; grounded: boolean }[] = [];
    const adj = new Map<string, string[]>();
    for (const chunk of layout.chunks) adj.set(chunk.id, []);
    for (const joint of layout.joints) {
      if (!intact.get(joint.id)) continue;
      if (joint.bodyB === GROUND_ID || joint.bodyA === GROUND_ID) continue;
      adj.get(joint.bodyA)!.push(joint.bodyB);
      adj.get(joint.bodyB)!.push(joint.bodyA);
    }
    const grounded = new Set<string>();
    for (const joint of layout.joints) {
      if (joint.kind !== 'ground' || !intact.get(joint.id)) continue;
      grounded.add(joint.bodyA === GROUND_ID ? joint.bodyB : joint.bodyA);
    }
    for (const chunk of layout.chunks) {
      if (seen.has(chunk.id)) continue;
      const stack = [chunk.id];
      seen.add(chunk.id);
      const ids: string[] = [];
      let isGrounded = false;
      while (stack.length) {
        const id = stack.pop()!;
        ids.push(id);
        if (grounded.has(id)) isGrounded = true;
        for (const next of adj.get(id)!) {
          if (seen.has(next)) continue;
          seen.add(next);
          stack.push(next);
        }
      }
      groups.push({ ids, grounded: isGrounded });
    }
    return { groups, grounded };
  }

  function supportRadius(ids: string[], poses: Map<string, BodyState>) {
    const corners: [number, number][] = [];
    for (const id of ids) {
      const pose = poses.get(id)!;
      const [hx, hy] = assembly.bodyHalfExtents(id);
      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          const [x, y] = rotateXy(pose, sx * hx, sy * hy);
          corners.push([x, y]);
        }
      }
    }
    if (!corners.length) return 0;
    // Bounding-disk radius about the mean, shrunk toward the narrow plan width.
    let mx = 0, my = 0;
    for (const [x, y] of corners) { mx += x; my += y; }
    mx /= corners.length; my /= corners.length;
    let maxR = 0, minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of corners) {
      maxR = Math.max(maxR, Math.hypot(x - mx, y - my));
      minX = Math.min(minX, x); maxX = Math.max(maxX, x);
      minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    }
    return Math.min(maxR, 0.5 * (maxX - minX), 0.5 * (maxY - minY));
  }

  function rotateXy(pose: BodyState, lx: number, ly: number): [number, number] {
    const [x, y] = [pose.position[0], pose.position[1]];
    // Footprint at z=0 uses the body's yaw (ignore small pitch/roll for the radius).
    const qw = pose.rotation[3], qz = pose.rotation[2];
    const s = 2 * qw * qz, c = 1 - 2 * qz * qz;
    // For small tilts the xy extent still tracks hx, hy closely; use extents as-is.
    return [x + c * lx - s * ly, y + s * lx + c * ly];
  }

  function evaluateBreaks(dt: number) {
    const intact = new Map(assembly.getJoints().map((joint) => [joint.id, joint.intact]));
    const poses = new Map(assembly.getBodies().map((body) => [body.id, body]));
    const scale = strengthScale(strength);
    const { groups, grounded } = components(intact);
    const groupOf = new Map<string, typeof groups[number]>();
    for (const group of groups) for (const id of group.ids) groupOf.set(id, group);
    const byId = new Map(layout.chunks.map((chunk) => [chunk.id, chunk]));
    stress.fill(0);

    const inertial = Math.hypot(agx, agy) * height; // ground accel in scene units
    const toBreak = new Set<string>();
    const poseErrors = new Map(assembly.getJoints().map((entry) => [entry.id, entry]));

    for (const joint of layout.joints) {
      if (!intact.get(joint.id)) continue;
      const strain = fiberStrain(joint.fiber[0], joint.fiber[1], joint.fiber[2], ux, uy) / material.strainLimit;
      let demand = strain;
      const poseError = poseErrors.get(joint.id)!;
      demand = Math.max(demand, poseError.separation / poseError.breakSeparation, poseError.angle / poseError.breakAngle);

      if (joint.kind === 'ground') {
        const group = groupOf.get(joint.bodyA);
        if (group?.grounded) {
          let mass = 0, comX = 0, comY = 0, comZ = 0;
          for (const id of group.ids) {
            const m = assembly.bodyMass(id);
            const p = poses.get(id)!;
            mass += m; comX += m * p.position[0]; comY += m * p.position[1]; comZ += m * p.position[2];
          }
          if (mass > 0) { comX /= mass; comY /= mass; comZ /= mass; }
          const radius = supportRadius(group.ids.filter((id) => grounded.has(id)), poses);
          const offset = Math.hypot(comX, comY);
          const imperfection = material.slendernessImperfection * Math.max(comZ, 0.01 * height);
          const lean = Math.max(offset, radius < imperfection ? imperfection : 0);
          const gravityMoment = mass * gravity * lean;
          let inertiaMoment = mass * inertial * Math.max(comZ, 0);
          // Flow drag on the members of a still-grounded group overturns it like inertia.
          if (hydroLoads) for (const id of group.ids) {
            const load = hydroLoads.get(id);
            if (load) inertiaMoment += assembly.bodyMass(id) * gravity * Math.hypot(load.drag[0], load.drag[1]) * Math.max(load.centerZ, 0);
          }
          const capacity = 0.45 * material.density * gravity * joint.area * joint.lever * group.ids.length * scale;
          // Share the component moment across remaining ground joints.
          const groundJoints = layout.joints.filter((entry) => entry.kind === 'ground' && intact.get(entry.id) && group.ids.includes(entry.bodyA)).length || 1;
          const momentDemand = (gravityMoment + inertiaMoment) / groundJoints;
          demand = Math.max(demand, capacity > 0 ? momentDemand / capacity : 0);
          if (radius + 1e-8 < imperfection) {
            demand = Math.max(demand, 1.05);
            const key = group.ids.slice().sort().join(',');
            if (!nudged.has(key)) {
              nudged.add(key);
              // Unstable equilibrium: a perfectly vertical needle would
              // otherwise sit on the ground after its anchors break.
              const yaw = Math.atan2(comY, comX) || 1.2;
              const mag = mass * gravity * 0.08 * Math.max(comZ, 0.1 * height);
              for (const id of group.ids) {
                assembly.applyAngularImpulse(id, {
                  x: -Math.sin(yaw) * mag * (assembly.bodyMass(id) / mass),
                  y: Math.cos(yaw) * mag * (assembly.bodyMass(id) / mass),
                  z: 0,
                });
              }
            }
          }
        }
      }

      const chunkA = joint.bodyA === GROUND_ID ? undefined : byId.get(joint.bodyA);
      const chunkB = joint.bodyB === GROUND_ID ? undefined : byId.get(joint.bodyB);
      if (chunkA) stress[chunkA.index] = Math.max(stress[chunkA.index], Math.min(demand, 1.5));
      if (chunkB) stress[chunkB.index] = Math.max(stress[chunkB.index], Math.min(demand, 1.5));
      if (demand >= 1) {
        toBreak.add(joint.id);
        if (breakLog.length < 8) breakLog.push(`${joint.id} d=${demand.toFixed(3)} strain=${strain.toFixed(3)}`);
      }
    }

    // A chunk with no downward support hangs briefly, then its remaining bonds give way.
    for (const chunk of layout.chunks) {
      const hasDown = layout.joints.some((joint) => {
        if (!intact.get(joint.id)) return false;
        if (joint.kind === 'ground' && joint.bodyA === chunk.id) return true;
        if (joint.kind !== 'stack') return false;
        const lower = joint.bodyA === chunk.id ? byId.get(joint.bodyB)! : joint.bodyB === chunk.id ? byId.get(joint.bodyA)! : undefined;
        return !!lower && lower.pivot[2] < chunk.pivot[2];
      });
      if (hasDown || chunk.z0 === 0 && grounded.has(chunk.id)) {
        hang[chunk.index] = 0;
        continue;
      }
      hang[chunk.index] += dt;
      if (hang[chunk.index] >= material.unsupportedDelay) {
        for (const joint of layout.joints) {
          if ((joint.bodyA === chunk.id || joint.bodyB === chunk.id) && intact.get(joint.id)) toBreak.add(joint.id);
        }
      }
    }

    const broken: string[] = [];
    for (const id of toBreak) {
      if (assembly.breakJoint(id)) broken.push(id);
    }
    afterBreaks(broken);
  }

  function afterBreaks(broken: string[]) {
    if (!broken.length) return;
    const after = new Map(assembly.getJoints().map((joint) => [joint.id, joint.intact]));
    const later = components(after);
    for (const chunk of layout.chunks) {
      const group = later.groups.find((entry) => entry.ids.includes(chunk.id));
      if (!group || group.grounded) continue;
      if (!kicked[chunk.index]) {
        kicked[chunk.index] = 1;
        // Fracture releases stored energy: give each freed piece a small,
        // deterministic tumble so stacked debris does not stay perfectly plumb.
        const m = assembly.bodyMass(chunk.id);
        const seed = Math.sin(chunk.index * 12.9898 + 78.233) * 43758.5453;
        const a = 2 * Math.PI * (seed - Math.floor(seed));
        const dir = Math.hypot(ux, uy) > 1e-9 ? Math.atan2(uy, ux) : a;
        const spin = m * gravity * (0.25 + 0.5 * chunk.fiber[2]) * Math.max(...chunk.halfExtents) * 0.6;
        assembly.applyAngularImpulse(chunk.id, { x: -Math.sin(dir) * spin, y: Math.cos(dir) * spin, z: 0.1 * spin * Math.cos(a) });
        const push = m * Math.sqrt(gravity * height) * 0.06 * (0.4 + chunk.fiber[2]);
        assembly.applyImpulse(chunk.id, { x: Math.cos(dir) * push, y: Math.sin(dir) * push, z: 0 });
      }
      const lost = layout.joints.some((joint) =>
        broken.includes(joint.id) && joint.kind !== 'side' && (joint.bodyA === chunk.id || joint.bodyB === chunk.id));
      markReleased(chunk, time, lost || hang[chunk.index] >= material.unsupportedDelay);
    }
  }


  function runSubsteps(maxSubsteps: number, timeBudgetMs: number): number {
    const started = performance.now();
    const sub = material.fixedTimestep;
    const budget = Number.isFinite(timeBudgetMs) ? Math.max(0, timeBudgetMs) : Infinity;
    const cap = Math.max(0, Math.min(Math.floor(maxSubsteps), MAX_CATCH_UP_SUBSTEPS));
    let guard = 0;
    let sinceBreak = 0;
    while (leftover >= sub - 1e-12 && guard < cap) {
      if (performance.now() - started > budget) break;
      leftover -= sub;
      time += sub;
      loadHook?.(sub);
      if (drive === 'quake') {
        const sample = groundMotion(time, strength);
        assembly.setGroundTranslation(sample[0] * height, sample[1] * height, -groundHz);
        assembly.step(sub);
        advanceOscillator(sub);
      } else {
        assembly.setGroundTranslation(0, 0, -groundHz);
        assembly.step(sub);
        const maxLinear = 4 * Math.sqrt(2 * gravity * height);
        assembly.clampMotion(maxLinear, 25, -height);
        assembly.dampenGroundBounce(0, meteorGroundRestitution, 0.06 * height);
      }
      if (meteorPlan) {
        const plowed = stepMeteorPlow(assembly, meteorPlan, time, {
          breakJoints: (ids) => { sim.breakJoints(ids); return ids.filter((id) => !assembly.getJoints().find((joint) => joint.id === id)?.intact); },
        });
        if (plowed?.broken.length && firstBreak === Infinity) firstBreak = time;
      }
      guard += 1;
      sinceBreak += 1;
      if (sinceBreak === 4) {
        evaluateBreaks(sub * 4);
        // Match the previous burst-of-4 step(): snap the oscillator
        // sample back to the current time so a long catch-up does not
        // drift from the off-by-one in advanceOscillator.
        hereGround = groundMotion(time, strength);
        sinceBreak = 0;
      }
    }
    if (sinceBreak) evaluateBreaks(sub * sinceBreak);
    hereGround = drive === 'quake' ? groundMotion(time, strength) : [0, 0];
    lastSubsteps = guard;
    lastStepMs = performance.now() - started;
    return guard;
  }

  const sim = {
    layout,
    gravity,
    assembly,
    bodyIds: layout.chunks.map((chunk) => chunk.id),
    /** Building chunks are mostly air; flooded rubble still sinks. */
    hydroMaterial: { bodyDensity: 1200, friction: material.friction, cohesion: 1 } as HydroMaterial,
    setLoadHook(hook: ((dt: number) => void) | null) { loadHook = hook; },
    setHydroLoads(loads: Map<string, HydroLoad> | null) { hydroLoads = loads; },
    /** Break bonds from outside (e.g. a meteor blast) and release whatever loses its support. */
    breakJoints(ids: string[]): number {
      const broken = ids.filter((id) => assembly.breakJoint(id));
      afterBreaks(broken);
      return broken.length;
    },
    get time() { return time; },
    get firstBreak() { return firstBreak; },
    get lastStepMs() { return lastStepMs; },
    get lastSubsteps() { return lastSubsteps; },
    get strainLimit() { return material.strainLimit; },
    get breakLog() { return breakLog; },
    get maxPoseError() { return assembly.maxPoseError; },
    get chunkCount() { return layout.chunks.length; },
    get roofDrift(): [number, number] { return [ux, uy]; },
    get groundDisplacement(): [number, number] {
      return [hereGround[0] * height, hereGround[1] * height];
    },
    get release() { return release; },
    get supportLost() { return supportLost; },
    get stress() { return stress; },
    setStrength,
    start(nextStrength?: number) {
      assembly.reset();
      drive = 'quake';
      time = 0;
      firstBreak = Infinity;
      meteorPlan = null;
      lastStepMs = 0;
      lastSubsteps = 0;
      leftover = 0;
      ux = uy = vx = vy = 0;
      hang.fill(0);
      kicked.fill(0);
      stress.fill(0);
      release.fill(Infinity);
      supportLost.fill(0);
      breakLog.length = 0;
      nudged.clear();
      if (nextStrength !== undefined) setStrength(nextStrength);
      else if (options.strength === undefined) setStrength(scenarioStrength());
      prevGround = groundMotion(-material.fixedTimestep, strength);
      hereGround = groundMotion(0, strength);
      agx = agy = 0;
      const [gx, gy] = sim.groundDisplacement;
      assembly.setGroundTranslation(gx, gy, -groundHz);
    },
    step(dt: number, limits?: QuakeStepLimits) {
      leftover += Number.isFinite(dt) ? Math.max(0, dt) : 0;
      runSubsteps(
        limits?.maxSubsteps ?? quakeFrameLimits.maxSubsteps,
        limits?.timeBudgetMs ?? quakeFrameLimits.timeBudgetMs,
      );
      // Drop unsimulated remainder so a stall cannot snowball across frames.
      if (leftover > material.fixedTimestep) leftover = 0;
    },
    /**
     * Advance the simulation to an absolute playback time.
     * Pass `quakeFrameLimits` from the animation loop so a long frame or
     * tab stall cannot catch-up-loop the main thread. Tests omit the
     * limits and run until the target (still hard-capped at 60 s of sim).
     */
    advanceTo(elapsed: number, limits?: QuakeStepLimits) {
      if (!Number.isFinite(elapsed)) return;
      const target = Math.max(0, elapsed);
      // Ignore tiny rewinds from frame jitter; only restart on a real seek-back.
      if (target + 1e-4 < time) {
        const was = drive;
        sim.start(strength);
        if (was === 'still') sim.setDrive('still');
      }
      if (target <= time + 1e-12) return;
      const sub = material.fixedTimestep;
      leftover = target - time;
      const defaultCap = Math.min(Math.ceil((target - time) / sub) + 2, MAX_CATCH_UP_SUBSTEPS);
      const maxSubsteps = limits?.maxSubsteps ?? defaultCap;
      const budget = limits?.timeBudgetMs ?? Infinity;
      runSubsteps(maxSubsteps, budget);
      // If the frame budget or substep cap cut the catch-up short, snap the
      // playback clock so later frames do not try to catch up again.
      if (limits && time < target - 1e-12) {
        time = target;
        leftover = 0;
      }
    },
    poses(): BodyState[] {
      return assembly.getBodies();
    },
    pose(id: string): BodyState {
      return assembly.getBody(id);
    },
    jointsIntact(): number {
      return assembly.getJoints().filter((joint) => joint.intact).length;
    },
    /** Test helper: remove every joint whose id is not in `keep`. */
    keepOnlyJoints(keep: Iterable<string>) {
      const allowed = new Set(keep);
      for (const joint of assembly.getJoints()) {
        if (!joint.intact || allowed.has(joint.id)) continue;
        assembly.breakJoint(joint.id);
      }
    },
    disableBodies(ids: Iterable<string>) {
      for (const id of ids) assembly.disableBody(id);
    },
    groundedChunks(): ChunkSpec[] {
      const intact = new Map(assembly.getJoints().map((joint) => [joint.id, joint.intact]));
      const { groups } = components(intact);
      const ids = new Set(groups.filter((group) => group.grounded).flatMap((group) => group.ids));
      return layout.chunks.filter((chunk) => ids.has(chunk.id));
    },
    releaseForCell(cell: number): { time: number; supportLost: boolean } {
      return { time: release[cell] ?? Infinity, supportLost: !!supportLost[cell] };
    },
    setDrive(next: PhysicsDrive) {
      drive = next;
      if (drive === 'still') {
        hereGround = [0, 0];
        prevGround = [0, 0];
        assembly.setGroundTranslation(0, 0, -groundHz);
      }
    },
    centerOfMass() {
      return assemblyCenterOfMass(assembly);
    },
    applyMeteorStrike() {
      const plan = planMeteorStrike(assembly, { height, halfWidth, halfDepth, gravity });
      meteorPlan = plan;
      const result = applyMeteorImpact(assembly, plan, {
        breakJoints: (ids) => { sim.breakJoints(ids); return ids.filter((id) => !assembly.getJoints().find((joint) => joint.id === id)?.intact); },
      });
      if (result.broken.length && firstBreak === Infinity) firstBreak = time;
      return result;
    },
    dispose() {
      assembly.dispose();
    },
  };

  sim.start(strength);
  return sim;
}

export type LandmarkQuakeSim = Awaited<ReturnType<typeof createLandmarkQuakeSim>>;

export function motionExtents(spec: LandmarkMotionSpec, height: number) {
  return { halfWidth: spec.halfWidth, halfDepth: spec.halfDepth, height };
}
