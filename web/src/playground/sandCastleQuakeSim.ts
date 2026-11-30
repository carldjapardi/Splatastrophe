/**
 * Playground adapter: run the damp-sand clump assembly through the Rapier
 * earthquake pose-texture path so each splat follows its clump.
 */
import { ground, quakeDuration } from './quakeProxy';
import { scenarioStrength } from './landmarkQuakeSim';
import { createSandCastleAssembly, sandCastleLayout, type SandCastleAssembly } from './sandCastlePhysics';
import type { BodyState } from '../physics';

export const sandCastlePoseWidth = 1024;

export interface SandCastleChunk {
  id: string;
  index: number;
  pivot: [number, number, number];
}

export async function createSandCastleQuakeSim() {
  const castle: SandCastleAssembly = await createSandCastleAssembly();
  const layout = {
    chunks: sandCastleLayout.clumps.map((clump) => ({
      id: `c${clump.id}`,
      index: clump.id,
      pivot: clump.position,
    })) as SandCastleChunk[],
  };
  const height = Math.max(0.001, sandCastleLayout.aabb.max[2] - sandCastleLayout.aabb.min[2] + sandCastleLayout.halfExtents[2]);
  const stress = new Float32Array(layout.chunks.length);
  const groundHz = 8;
  let time = 0;
  let firstBreak = Infinity;
  let strength = scenarioStrength();

  function applyGround(at: number) {
    const [gx, gy] = ground(at, strength);
    // The proxy traces are tiny fractions; scale to ~10 cm of beach motion
    // at strength 1, enough to snap the weak sand joints.
    castle.assembly.setGroundTranslation(gx * height * 2.5, gy * height * 2.5, -groundHz);
  }

  function updateStress() {
    stress.fill(0);
    const counts = new Float32Array(stress.length);
    for (const joint of castle.assembly.getJoints()) {
      if (joint.bodyB === '__ground__') continue;
      const demand = Math.max(
        joint.separation / Math.max(joint.breakSeparation, 1e-6),
        joint.angle / Math.max(joint.breakAngle, 1e-6),
      );
      for (const id of [joint.bodyA, joint.bodyB]) {
        if (!id.startsWith('c')) continue;
        const index = Number(id.slice(1));
        if (index < 0 || index >= stress.length) continue;
        stress[index] += demand;
        counts[index] += 1;
      }
    }
    for (let i = 0; i < stress.length; i++) {
      stress[i] = counts[i] ? Math.min(1, stress[i] / counts[i]) : 0;
    }
  }

  const sim = {
    layout,
    height,
    get time() { return time; },
    get firstBreak() { return firstBreak; },
    get stress() { return stress; },
    get chunkCount() { return layout.chunks.length; },
    start(nextStrength?: number) {
      if (nextStrength !== undefined) strength = nextStrength;
      castle.assembly.reset();
      time = 0;
      firstBreak = Infinity;
      stress.fill(0);
    },
    step(dt: number) {
      const sub = castle.material.fixedTimestep;
      let left = Math.min(Number.isFinite(dt) ? Math.max(0, dt) : 0, 0.05);
      let guard = 0;
      while (left >= sub - 1e-12 && guard < 4) {
        time += sub;
        applyGround(time);
        const broken = castle.step(sub);
        if (broken.length && firstBreak === Infinity) firstBreak = time;
        left -= sub;
        guard += 1;
      }
      updateStress();
    },
    advanceTo(elapsed: number) {
      if (elapsed + 1e-9 < time) sim.start(strength);
      if (elapsed <= 0) return;
      while (time < elapsed - 1e-10) sim.step(Math.min(0.05, elapsed - time));
    },
    poses(): BodyState[] {
      return castle.assembly.getBodies();
    },
    releaseForCell(): { time: number; supportLost: boolean } {
      return { time: firstBreak, supportLost: firstBreak < Infinity };
    },
    duration() {
      return quakeDuration;
    },
    dispose() {
      castle.dispose();
    },
  };

  return sim;
}

export type SandCastleQuakeSim = Awaited<ReturnType<typeof createSandCastleQuakeSim>>;
