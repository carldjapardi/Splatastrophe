import type { FloodTarget } from './floodPhysics';
import { rotatedHalfExtents } from './floodPhysics';
import type { ObstacleSpec } from './bondedTowerSim';
import { rotate } from '../physics/math';

/** Frame of web/public/models/giant-cat.json (experiments/giant_cat/build_cat_assets.py). */
export interface GiantCatModel {
  assets: { body: string; paw: string };
  /** Height 1, ground z 0, faces +y, the cat's right side +x. */
  elbow: [number, number, number];
  paw: [number, number, number];
  pawRadius: number;
  hulls: Record<string, number[]>;
}

type V3 = [number, number, number];
type Q = [number, number, number, number];

export const catDuration = 12;
export const catSwipeStart = 1.6;
/**
 * Swipe lengths (s) offered in the UI. Scene time is real time, so a 207 m cat swats on a
 * Froude-scaled clock: a house cat's ~0.1 s bat at 0.3 m scales by sqrt(690) to ~2.6 s.
 * Slower paws stay in contact longer and topple more; faster ones fling debris farther.
 */
export const catSwipeOptions = [2.6, 1.8, 1.2] as const;
export const catDefaultSwipe = 1.8;
/** The offline video's cat: 207 m tall beside the 92 m Campanile. */
export const catToTower = 2.24;

const deg = Math.PI / 180;
const raisedPitch = 105 * deg;
const windup = -40 * deg;
const followThrough = 50 * deg;

const smooth = (t: number) => {
  const u = Math.max(0, Math.min(1, t));
  return u * u * (3 - 2 * u);
};
const axisQuat = (axis: 0 | 1 | 2, angle: number): Q => {
  const q: Q = [0, 0, 0, Math.cos(angle / 2)];
  q[axis] = Math.sin(angle / 2);
  return q;
};
export function quatMul(a: readonly number[], b: readonly number[]): Q {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
function quatFromUp(direction: V3): Q {
  // Shortest rotation taking +y (the capsule axis) onto `direction`.
  const [x, y, z] = direction;
  const w = 1 + y;
  if (w < 1e-6) return [0, 0, 1, 0];
  const n = Math.hypot(z, 0, -x, w);
  return [z / n, 0, -x / n, w / n];
}

export interface CatPlan {
  /** Cat height (scene units). */
  size: number;
  /** Ground point under the model origin, physics frame. */
  origin: V3;
  /** Yaw taking the model's +y onto the scene's +x (toward the building). */
  rotation: Q;
  /** Elbow (forearm pivot), physics frame. */
  elbow: V3;
  /** Rest forearm from the elbow to the paw, model frame scaled by `size`. */
  forearm: V3;
  radius: number;
  height: number;
  /** Swipe length (s); see catSwipeOptions. */
  swipe: number;
}

/** Local forearm rotation (model frame): raise the paw forward, wind up outward, then bat inward. */
export function sampleCatPaw(time: number, seconds = catDefaultSwipe) {
  const t = Number.isFinite(time) ? Math.max(0, time) : 0;
  const swipeEnd = catSwipeStart + seconds;
  // Swing the forearm outward first, then lift it, so the rising paw clears the building.
  const wind = smooth(t / .8);
  const raise = smooth((t - .3) / 1.1);
  const lower = smooth((t - swipeEnd - .5) / 1.5);
  const swipe = smooth((t - catSwipeStart) / seconds);
  const pitch = raisedPitch * raise * (1 - lower);
  const swing = (windup * wind + (followThrough - windup) * swipe) * (1 - lower);
  return {
    time: t,
    pitch,
    swing,
    rotation: quatMul(axisQuat(2, swing), axisQuat(0, pitch)),
    contact: t >= catSwipeStart && t < swipeEnd + .3,
    done: t >= swipeEnd + 2,
  };
}

export function planCatSwipe(target: FloodTarget, height: number, model: GiantCatModel, swipe = catDefaultSwipe): CatPlan | null {
  if (!(height > 0) || !Number.isFinite(height) || !target.bodyIds.length) return null;
  const size = catToTower * height;
  const forearm = [0, 1, 2].map(k => (model.paw[k] - model.elbow[k]) * size) as V3;
  const length = Math.hypot(...forearm);
  // Horizontal reach of the raised paw: aim it at the building's centre line.
  const reach = length * Math.sin(raisedPitch);
  let lo = Infinity, hi = -Infinity, cy = 0;
  for (const id of target.bodyIds) {
    const body = target.assembly.getBody(id);
    const half = rotatedHalfExtents(body.rotation, target.assembly.bodyHalfExtents(id));
    lo = Math.min(lo, body.position[0] - half[0]); hi = Math.max(hi, body.position[0] + half[0]);
    cy += body.position[1] / target.bodyIds.length;
  }
  const rotation = axisQuat(2, -Math.PI / 2);
  const elbowLocal = rotate(rotation, model.elbow.map(v => v * size) as V3);
  const elbow: V3 = [(lo + hi) / 2 - reach, cy, elbowLocal[2]];
  return {
    size, rotation, elbow, forearm, height, swipe,
    origin: [elbow[0] - elbowLocal[0], elbow[1] - elbowLocal[1], 0],
    radius: model.pawRadius * size,
  };
}

/** World pose of the paw tip and the forearm body (physics frame). */
export function catPawPose(plan: CatPlan, time: number) {
  const sample = sampleCatPaw(time, plan.swipe);
  const rotation = quatMul(plan.rotation, sample.rotation);
  const offset = rotate(rotation, plan.forearm);
  return {
    ...sample,
    bodyRotation: rotation,
    tip: [plan.elbow[0] + offset[0], plan.elbow[1] + offset[1], plan.elbow[2] + offset[2]] as V3,
  };
}

/** Convex body and head hulls plus the forearm capsule, for sims that take obstacles. */
export function catObstacles(plan: CatPlan, model: GiantCatModel): ObstacleSpec[] {
  const length = Math.hypot(...plan.forearm);
  const direction = plan.forearm.map(v => v / length) as V3;
  return [
    {
      position: plan.origin, rotation: plan.rotation,
      shapes: Object.values(model.hulls).map(points => ({ kind: 'hull' as const, points: new Float32Array(points.map(v => v * plan.size)) })),
    },
    {
      position: plan.elbow, rotation: plan.rotation,
      shapes: [{
        kind: 'capsule' as const, radius: plan.radius, halfHeight: Math.max(0, length / 2 - plan.radius),
        offset: direction.map(v => v * length / 2) as V3, rotation: quatFromUp(direction),
      }],
    },
  ];
}

interface ObstacleSim {
  setObstacles(list: readonly ObstacleSpec[] | null): void;
  poseObstacle(index: number, position: readonly [number, number, number], rotation: readonly [number, number, number, number]): void;
}
const hasObstacles = (target: FloodTarget): target is FloodTarget & ObstacleSim => 'setObstacles' in target;

/**
 * Paw contact loads. Standing members are kinematic, so the paw pushes them through contact
 * impulses (like Oski's hands); released debris collides with the paw and the body in Rapier.
 */
export function attachCatSwipe(target: FloodTarget, plan: CatPlan, model: GiantCatModel, strength = 1) {
  const { assembly } = target;
  const power = Number.isFinite(strength) ? Math.max(0, Math.min(2, strength)) : 0;
  const totalMass = target.bodyIds.reduce((sum, id) => sum + assembly.bodyMass(id), 0);
  const rapier = hasObstacles(target) ? target : null;
  rapier?.setObstacles(catObstacles(plan, model));
  let time = 0;
  let impulse = 0;
  let contacts = 0;
  let disposed = false;
  target.setLoadHook((dt) => {
    if (disposed || !(dt > 0) || !Number.isFinite(dt)) return;
    const previous = catPawPose(plan, time);
    time += dt;
    const pose = catPawPose(plan, time);
    rapier?.poseObstacle(1, plan.elbow, pose.bodyRotation);
    contacts = 0;
    if (!pose.contact || power === 0) return;
    const velocity = [0, 1, 2].map(k => (pose.tip[k] - previous.tip[k]) / dt);
    const speed = Math.hypot(velocity[0], velocity[1]);
    if (speed < 1e-9) return;
    const dir = [velocity[0] / speed, velocity[1] / speed];
    const hits: {id: string; force: number; at: V3}[] = [];
    for (const id of target.bodyIds) {
      if (rapier && assembly.isBodyDynamic(id)) continue;
      const body = assembly.getBody(id);
      const half = rotatedHalfExtents(body.rotation, assembly.bodyHalfExtents(id));
      const at = [0, 1, 2].map(k => Math.max(body.position[k] - half[k], Math.min(body.position[k] + half[k], pose.tip[k]))) as V3;
      const gap = Math.hypot(at[0] - pose.tip[0], at[1] - pose.tip[1], at[2] - pose.tip[2]);
      if (gap >= plan.radius) continue;
      const own = assembly.bodyVelocity(id);
      const closing = speed - (own[0] * dir[0] + own[1] * dir[1]);
      const acceleration = Math.max(0, 8000 * target.gravity * (plan.radius - gap) / plan.height + 25 * closing);
      hits.push({id, at, force: assembly.bodyMass(id) * Math.min(800 * target.gravity * power, acceleration)});
    }
    const sum = hits.reduce((value, hit) => value + hit.force, 0);
    const scale = Math.min(1, totalMass * target.gravity * power / Math.max(sum, 1e-12));
    for (const hit of hits) {
      const amount = hit.force * scale * dt;
      if (!(amount > 0)) continue;
      assembly.applyImpulse(hit.id, {x: amount * dir[0], y: amount * dir[1], z: 0}, {x: hit.at[0], y: hit.at[1], z: hit.at[2]});
      impulse += amount;
      contacts += 1;
    }
  });
  return {
    get time() { return time; },
    get impulse() { return impulse; },
    get contacts() { return contacts; },
    dispose() {
      if (disposed) return;
      disposed = true;
      target.setLoadHook(null);
      rapier?.setObstacles(null);
    },
  };
}
