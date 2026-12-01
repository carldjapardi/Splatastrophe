/**
 * Crumbly damp-sand assembly for the imaginary sand-castle landmark.
 *
 * Many small rigid clumps (not 2×2×2 masonry chunks) are held by weak
 * breakable joints that fail under low tensile or shear strain, so the
 * keep can crumble grain-like. Sleeping bodies and disabled CCD keep a
 * couple thousand clumps closer to real-time in the browser.
 *
 * Playground crumbling still needs PR #87's chunk-pose texture/shader to
 * drive per-clump splat transforms. This module is the entry point to
 * wire once that path lands. Do not replace the default masonry
 * earthquake used by other landmarks.
 */
import layoutJson from '../../public/models/sand-castle-clumps.json';
import {
  createBreakableAssembly,
  GROUND_ID,
  type AssemblySpec,
  type BreakableAssembly,
} from '../physics';

export const SAND_CASTLE_LAYOUT_PATH = 'models/sand-castle-clumps.json';

export interface SandCastleMaterial {
  name: string;
  notes: string;
  strainLimit: number;
  shearStrainLimit: number;
  cohesion: number;
  unsupportedDelay: number;
  slendernessImperfection: number;
  breakAngle: number;
  breakSeparationScale: number;
  density: number;
  friction: number;
  restitution: number;
  linearDamping: number;
  angularDamping: number;
  fixedTimestep: number;
  sleepLinearThreshold: number;
  sleepAngularThreshold: number;
  chunkGroup: string;
  spacing_m: number;
}

export interface SandCastleClump {
  id: number;
  position: [number, number, number];
  halfExtents: [number, number, number];
  /** False for buried clumps, which start kinematic until a neighbor is released. */
  surface?: boolean;
}

export interface SandCastleJoint {
  id: string;
  bodyA: number;
  bodyB: number;
  kind: 'side' | 'stack' | 'ground';
  anchorWorld: [number, number, number];
}

export interface SandCastleLayout {
  spacing: number;
  count: number;
  jointCount: number;
  halfExtents: [number, number, number];
  surfaceCount?: number;
  aabb: { min: [number, number, number]; max: [number, number, number] };
  material: SandCastleMaterial;
  clumps: SandCastleClump[];
  joints: SandCastleJoint[];
}

export const sandCastleLayout = layoutJson as SandCastleLayout;
export const sandCastleMaterial = sandCastleLayout.material;

/**
 * Rapier fixed joints are not continuum elements, so authored strain
 * (0.0025–0.0035) times spacing is only a couple of millimeters and
 * shatters under gravity sag. Scale that strain into a still-weak slack
 * (about 2–3 cm) so the keep stands at rest and crumbles in a shake.
 */
function jointSlack(layout: SandCastleLayout): number {
  const strain = Math.min(layout.material.strainLimit, layout.material.shearStrainLimit);
  // A hollow surface crust (buried clumps have no collider until they
  // are exposed) sags more than a fully jointed volume, so keep a few
  // centimeters of slack. Still weak enough to crumble in a shake.
  return Math.max(0.05, layout.spacing * strain * 24);
}

function clumpId(id: number): string {
  return `c${id}`;
}

function clampHalfExtents(clump: SandCastleClump): [number, number, number] {
  const [hx, hy, hz] = clump.halfExtents;
  const floor = 0.002;
  const maxHz = Math.max(0.04, clump.position[2] - floor);
  return [hx, hy, Math.min(hz, maxHz)];
}

/** Convert the baked clump layout into a Rapier assembly spec, in meters, z-up. */
export function sandCastleAssemblySpec(layout: SandCastleLayout = sandCastleLayout): AssemblySpec {
  const material = layout.material;
  const slack = jointSlack(layout);
  const bodies = layout.clumps.map((clump) => ({
    id: clumpId(clump.id),
    halfExtents: clampHalfExtents(clump),
    position: clump.position,
    kinematic: clump.surface === false,
  }));
  const byId = new Map(layout.clumps.map((clump) => [clump.id, clump]));
  const joints: AssemblySpec['joints'] = layout.joints.map((joint) => {
    const a = byId.get(joint.bodyA);
    const b = byId.get(joint.bodyB);
    if (!a || !b) throw new Error(`joint ${joint.id} references a missing clump`);
    return {
      id: joint.id,
      bodyA: clumpId(joint.bodyA),
      bodyB: clumpId(joint.bodyB),
      anchorA: [
        joint.anchorWorld[0] - a.position[0],
        joint.anchorWorld[1] - a.position[1],
        joint.anchorWorld[2] - a.position[2],
      ],
      anchorB: [
        joint.anchorWorld[0] - b.position[0],
        joint.anchorWorld[1] - b.position[1],
        joint.anchorWorld[2] - b.position[2],
      ],
      breakSeparation: slack,
      breakAngle: material.breakAngle,
    };
  });

  for (const clump of layout.clumps) {
    const halfExtents = clampHalfExtents(clump);
    if (clump.position[2] - halfExtents[2] > 0.03) continue;
    joints.push({
      id: `ground:${clump.id}`,
      bodyA: clumpId(clump.id),
      bodyB: GROUND_ID,
      anchorA: [0, 0, -halfExtents[2]],
      anchorB: [clump.position[0], clump.position[1], 8],
      breakSeparation: slack,
      breakAngle: material.breakAngle,
    });
  }

  return {
    gravity: [0, 0, -9.81],
    density: material.density,
    friction: material.friction,
    restitution: material.restitution,
    linearDamping: material.linearDamping,
    angularDamping: material.angularDamping,
    fixedTimestep: material.fixedTimestep,
    canSleep: true,
    ccd: false,
    solverIterations: 4,
    movingSolverIterations: 2,
    groundHalfExtents: [24, 24, 8],
    bodies,
    joints,
  };
}

function neighborMap(layout: SandCastleLayout): Map<number, number[]> {
  const inv = 1 / layout.spacing;
  const at = new Map<string, number>();
  const key = (x: number, y: number, z: number) => `${x},${y},${z}`;
  for (const clump of layout.clumps) {
    at.set(key(
      Math.round(clump.position[0] * inv),
      Math.round(clump.position[1] * inv),
      Math.round(clump.position[2] * inv),
    ), clump.id);
  }
  const neighbors = new Map<number, number[]>();
  const offsets: Array<[number, number, number]> = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
  ];
  for (const clump of layout.clumps) {
    const ix = Math.round(clump.position[0] * inv);
    const iy = Math.round(clump.position[1] * inv);
    const iz = Math.round(clump.position[2] * inv);
    const ids: number[] = [];
    for (const [dx, dy, dz] of offsets) {
      const other = at.get(key(ix + dx, iy + dy, iz + dz));
      if (other !== undefined) ids.push(other);
    }
    neighbors.set(clump.id, ids);
  }
  return neighbors;
}

export interface SandCastleAssembly {
  layout: SandCastleLayout;
  material: SandCastleMaterial;
  assembly: BreakableAssembly;
  clumpCount: number;
  jointCount: number;
  released: Float32Array;
  step(dt: number): string[];
  /** Break bonds from outside (e.g. a meteor blast) with the same release bookkeeping. */
  breakJoints(ids: string[]): string[];
  reset(): void;
  dispose(): void;
}

export async function createSandCastleAssembly(
  layout: SandCastleLayout = sandCastleLayout,
): Promise<SandCastleAssembly> {
  const assembly = await createBreakableAssembly(sandCastleAssemblySpec(layout));
  const neighbors = neighborMap(layout);
  const released = new Float32Array(layout.clumps.length);
  const jointBodies = new Map<string, [number, number]>();
  for (const joint of layout.joints) jointBodies.set(joint.id, [joint.bodyA, joint.bodyB]);
  // Ground joints are added in the spec with id `ground:${id}`.
  for (const clump of layout.clumps) {
    if (clump.position[2] - clampHalfExtents(clump)[2] <= 0.03) {
      jointBodies.set(`ground:${clump.id}`, [clump.id, clump.id]);
    }
  }
  let clock = 0;
  let brokenTotal = 0;
  const pending = new Set<number>();
  const markReleased = (ids: Iterable<number>, at: number) => {
    for (const id of ids) {
      if (id >= 0 && id < released.length && released[id] === 0) released[id] = at;
    }
  };
  const activateFrom = (ids: Iterable<number>) => {
    for (const id of ids) {
      for (const neighbor of neighbors.get(id) ?? []) {
        if (assembly.activateBody(clumpId(neighbor))) pending.add(neighbor);
      }
    }
  };
  const releaseMoved = (at: number) => {
    const threshold = 0.2 * layout.spacing;
    for (const id of [...pending]) {
      const pose = assembly.getBody(clumpId(id));
      const rest = layout.clumps[id]?.position;
      if (!rest) continue;
      const dx = pose.position[0] - rest[0];
      const dy = pose.position[1] - rest[1];
      const dz = pose.position[2] - rest[2];
      if (Math.hypot(dx, dy, dz) > threshold) {
        if (released[id] === 0) released[id] = at;
        pending.delete(id);
      }
    }
  };
  const onBroken = (broken: string[]) => {
    if (!broken.length) return;
    brokenTotal += broken.length;
    if (brokenTotal >= 40) assembly.setSolverIterations(2);
    const ids: number[] = [];
    for (const id of broken) {
      const pair = jointBodies.get(id);
      if (pair) ids.push(pair[0], pair[1]);
    }
    markReleased(ids, clock);
    activateFrom(ids);
  };
  return {
    layout,
    material: layout.material,
    assembly,
    clumpCount: layout.clumps.length,
    jointCount: assembly.jointCount,
    released,
    breakJoints(ids: string[]) {
      const broken = ids.filter((id) => assembly.breakJoint(id));
      onBroken(broken);
      return broken;
    },
    step(dt: number) {
      const broken = assembly.step(dt);
      clock += Number.isFinite(dt) ? Math.max(0, dt) : 0;
      onBroken(broken);
      releaseMoved(clock);
      return broken;
    },
    reset() {
      clock = 0;
      brokenTotal = 0;
      released.fill(0);
      pending.clear();
      assembly.setSolverIterations(4);
      assembly.reset();
    },
    dispose() {
      assembly.dispose();
    },
  };
}
