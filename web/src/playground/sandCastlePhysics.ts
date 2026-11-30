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
  return Math.max(0.022, layout.spacing * strain * 12);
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
    groundHalfExtents: [24, 24, 8],
    bodies,
    joints,
  };
}

export interface SandCastleAssembly {
  layout: SandCastleLayout;
  material: SandCastleMaterial;
  assembly: BreakableAssembly;
  clumpCount: number;
  jointCount: number;
  step(dt: number): string[];
  dispose(): void;
}

export async function createSandCastleAssembly(
  layout: SandCastleLayout = sandCastleLayout,
): Promise<SandCastleAssembly> {
  const assembly = await createBreakableAssembly(sandCastleAssemblySpec(layout));
  return {
    layout,
    material: layout.material,
    assembly,
    clumpCount: layout.clumps.length,
    jointCount: assembly.jointCount,
    step(dt: number) {
      return assembly.step(dt);
    },
    dispose() {
      assembly.dispose();
    },
  };
}
