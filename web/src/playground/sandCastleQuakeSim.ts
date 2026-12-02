/**
 * Playground adapter: run the damp-sand clump assembly through the Rapier
 * earthquake pose-texture path so each splat follows its clump.
 */
import { ground, isUnderSiteStrength, quakeDuration, quakeGravityPerHeight } from './quakeProxy';
import { quakeFrameLimits, scenarioStrength, type QuakeStepLimits } from './landmarkQuakeSim';
import { createSandCastleAssembly, sandCastleLayout, type SandCastleAssembly } from './sandCastlePhysics';
import type { BodyState } from '../physics';
import type { HydroMaterial } from './floodPhysics';
import {
  applyMeteorImpact, assemblyCenterOfMass, meteorGroundRestitution,
  planMeteorStrike, stepMeteorPlow, type MeteorPlan, type PhysicsDrive,
} from './meteorStrike';

/** Pose texture must be at least as wide as the clump count (one texel column each). */
export const sandCastlePoseWidth = Math.max(1024, sandCastleLayout.count);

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
  let meteorPlan: MeteorPlan | null = null;
  let lastStepMs = 0;
  let lastSubsteps = 0;
  let leftover = 0;
  let drive: PhysicsDrive = 'quake';
  let strength = scenarioStrength();
  const MAX_CATCH_UP_SUBSTEPS = 120 * 60;
  let loadHook: ((dt: number) => void) | null = null;

  function groundMotionScale() { return isUnderSiteStrength(strength) ? 9.81 / quakeGravityPerHeight : height * 2.5; }

  function applyGround(at: number) {
    const [gx, gy] = ground(at, strength);
    const scale = groundMotionScale();
    castle.assembly.setGroundTranslation(gx * scale, gy * scale, -groundHz);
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

  function runSubsteps(maxSubsteps: number, timeBudgetMs: number): number {
    const started = performance.now();
    const sub = castle.material.fixedTimestep;
    const budget = Number.isFinite(timeBudgetMs) ? Math.max(0, timeBudgetMs) : Infinity;
    const cap = Math.max(0, Math.min(Math.floor(maxSubsteps), MAX_CATCH_UP_SUBSTEPS));
    let guard = 0;
    while (leftover >= sub - 1e-12 && guard < cap) {
      if (performance.now() - started > budget) break;
      leftover -= sub;
      time += sub;
      if (drive === 'quake') applyGround(time);
      else castle.assembly.setGroundTranslation(0, 0, -8);
      loadHook?.(sub);
      const broken = castle.step(sub);
      if (broken.length && firstBreak === Infinity) firstBreak = time;
      if (drive === 'still') {
        const maxLinear = 4 * Math.sqrt(2 * 9.81 * height);
        castle.assembly.clampMotion(maxLinear, 25, -height);
        castle.assembly.dampenGroundBounce(0, meteorGroundRestitution, 0.05 * height);
      }
      if (meteorPlan) {
        const plowed = stepMeteorPlow(castle.assembly, meteorPlan, time, {
          breakJoints: (ids) => castle.breakJoints(ids),
        });
        if (plowed?.broken.length && firstBreak === Infinity) firstBreak = time;
      }
      guard += 1;
    }
    if (guard) updateStress();
    lastSubsteps = guard;
    lastStepMs = performance.now() - started;
    return guard;
  }

  const sim = {
    layout,
    height,
    assembly: castle.assembly,
    bodyIds: layout.chunks.map((chunk) => chunk.id),
    gravity: 9.81,
    hydroMaterial: {
      bodyDensity: castle.material.density, friction: castle.material.friction, cohesion: castle.material.cohesion,
    } as HydroMaterial,
    setLoadHook(hook: ((dt: number) => void) | null) { loadHook = hook; },
    breakJoints(ids: string[]): number {
      const broken = castle.breakJoints(ids);
      if (broken.length && firstBreak === Infinity) firstBreak = time;
      return broken.length;
    },
    get time() { return time; },
    get groundMotionScale() { return groundMotionScale(); },
    get firstBreak() { return firstBreak; },
    get lastStepMs() { return lastStepMs; },
    get lastSubsteps() { return lastSubsteps; },
    get stress() { return stress; },
    get chunkCount() { return layout.chunks.length; },
    get releaseTime() { return castle.released; },
    start(nextStrength?: number) {
      // Re-read the magnitude so a still start (strength 0) does not stick for the next earthquake.
      strength = nextStrength ?? scenarioStrength();
      drive = 'quake';
      castle.reset();
      time = 0;
      firstBreak = Infinity;
      meteorPlan = null;
      lastStepMs = 0;
      lastSubsteps = 0;
      leftover = 0;
      stress.fill(0);
    },
    step(dt: number, limits?: QuakeStepLimits) {
      leftover += Number.isFinite(dt) ? Math.max(0, dt) : 0;
      runSubsteps(
        limits?.maxSubsteps ?? quakeFrameLimits.maxSubsteps,
        limits?.timeBudgetMs ?? quakeFrameLimits.timeBudgetMs,
      );
      // Drop unsimulated remainder so a stall cannot snowball across frames.
      if (leftover > castle.material.fixedTimestep) leftover = 0;
    },
    /**
     * Advance to an absolute playback time. Pass `quakeFrameLimits` from the
     * animation loop so a long frame or tab stall cannot freeze the tab.
     */
    advanceTo(elapsed: number, limits?: QuakeStepLimits) {
      if (!Number.isFinite(elapsed)) return;
      const target = Math.max(0, elapsed);
      if (target + 1e-4 < time) {
        const was = drive;
        sim.start(strength);
        if (was === 'still') sim.setDrive('still');
      }
      if (target <= time + 1e-12) return;
      const sub = castle.material.fixedTimestep;
      leftover = target - time;
      const defaultCap = Math.min(Math.ceil((target - time) / sub) + 2, MAX_CATCH_UP_SUBSTEPS);
      const maxSubsteps = limits?.maxSubsteps ?? defaultCap;
      const budget = limits?.timeBudgetMs ?? Infinity;
      runSubsteps(maxSubsteps, budget);
      if (limits && time < target - 1e-12) {
        time = target;
        leftover = 0;
      }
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
    setDrive(next: PhysicsDrive) {
      drive = next;
      if (drive === 'still') castle.assembly.setGroundTranslation(0, 0, -8);
    },
    centerOfMass() {
      return assemblyCenterOfMass(castle.assembly);
    },
    applyMeteorStrike() {
      const aabb = sandCastleLayout.aabb;
      const plan = planMeteorStrike(castle.assembly, {
        height,
        halfWidth: Math.max(0.05, 0.5 * (aabb.max[0] - aabb.min[0])),
        halfDepth: Math.max(0.05, 0.5 * (aabb.max[1] - aabb.min[1])),
        gravity: 9.81,
      });
      meteorPlan = plan;
      const result = applyMeteorImpact(castle.assembly, plan, {
        breakJoints: (ids) => castle.breakJoints(ids),
      });
      if (result.broken.length && firstBreak === Infinity) firstBreak = time;
      return result;
    },
    dispose() {
      castle.dispose();
    },
  };

  return sim;
}

export type SandCastleQuakeSim = Awaited<ReturnType<typeof createSandCastleQuakeSim>>;
