import type { FloodTarget } from './floodPhysics';
import { rotatedHalfExtents } from './floodPhysics';

export const oskiDuration = 12;
export const oskiContactTime = 1;
export const oskiReleaseTime = 3.5;

export interface OskiPlan {
  height: number;
  faceX: number;
  handY: number;
  handZ: number;
  radius: number;
}

const smooth = (t: number) => {
  const u = Math.max(0, Math.min(1, t));
  return u * u * (3 - 2 * u);
};

export function sampleOski(time: number, plan: OskiPlan) {
  const t = Number.isFinite(time) ? Math.max(0, time) : 0;
  const reach = smooth(t / oskiContactTime);
  const push = smooth((t - oskiContactTime) / (oskiReleaseTime - oskiContactTime));
  const retreat = smooth(t - oskiReleaseTime);
  return {
    time: t,
    reach: reach * (1 - retreat),
    push: push * (1 - retreat),
    handX: plan.faceX + plan.height * (-.16 * (1 - reach) + .14 * push - .3 * retreat),
    contact: t >= oskiContactTime && t < oskiReleaseTime,
  };
}

export function planOskiPush(target: FloodTarget, height: number): OskiPlan | null {
  if (!(height > 0) || !Number.isFinite(height)) return null;
  const handZ = .64 * height;
  const radius = .055 * height;
  const bodies = target.bodyIds.map(id => {
    const body = target.assembly.getBody(id);
    return { body, half: rotatedHalfExtents(body.rotation, target.assembly.bodyHalfExtents(id)) };
  }).filter(({body, half}) => Math.abs(body.position[2] - handZ) <= half[2] + radius);
  if (!bodies.length) return null;
  const depth = Math.max(...bodies.map(({body, half}) => Math.abs(body.position[1]) + half[1]));
  const handY = Math.min(.085 * height, .65 * depth);
  const touched = bodies.filter(({body, half}) => Math.min(Math.abs(body.position[1] - handY), Math.abs(body.position[1] + handY)) <= half[1] + radius);
  if (!touched.length) return null;
  return { height, radius, handY, handZ, faceX: Math.min(...touched.map(({body, half}) => body.position[0] - half[0])) };
}

export function attachOskiPush(target: FloodTarget, plan: OskiPlan, strength: number) {
  const { assembly } = target;
  const power = Number.isFinite(strength) ? Math.max(0, Math.min(2, strength)) : 0;
  const totalMass = target.bodyIds.reduce((sum, id) => sum + assembly.bodyMass(id), 0);
  let time = 0;
  let impulse = 0;
  let contacts = 0;
  let handX = sampleOski(0, plan).handX;
  let disposed = false;
  target.setLoadHook((dt) => {
    if (disposed || !(dt > 0) || !Number.isFinite(dt)) return;
    const previous = sampleOski(time, plan);
    time += dt;
    const sample = sampleOski(time, plan);
    handX = sample.handX;
    contacts = 0;
    if (time < oskiContactTime || time >= oskiReleaseTime + 1) return;
    const handVelocity = (sample.handX - previous.handX) / dt;
    const hits: {id: string; force: number; faceX: number; y: number; z: number}[] = [];
    for (const id of target.bodyIds) {
      const body = assembly.getBody(id);
      const half = rotatedHalfExtents(body.rotation, assembly.bodyHalfExtents(id));
      const faceX = body.position[0] - half[0];
      const penetration = sample.handX - faceX;
      if (penetration <= 0 || faceX < plan.faceX - .2 * plan.height) continue;
      const y = body.position[1] < 0 ? -plan.handY : plan.handY;
      const dy = Math.max(0, Math.abs(body.position[1] - y) - half[1]);
      const dz = Math.max(0, Math.abs(body.position[2] - plan.handZ) - half[2]);
      if (Math.hypot(dy, dz) >= plan.radius) continue;
      handX = Math.min(handX, faceX);
      const velocity = assembly.bodyVelocity(id)[0];
      const acceleration = Math.max(0, 8000 * target.gravity * penetration / plan.height + 25 * (handVelocity - velocity));
      const force = assembly.bodyMass(id) * Math.min(800 * target.gravity * power, acceleration);
      hits.push({id, force, faceX, y: Math.max(body.position[1] - half[1], Math.min(body.position[1] + half[1], y)),
        z: Math.max(body.position[2] - half[2], Math.min(body.position[2] + half[2], plan.handZ))});
    }
    if (!sample.contact || power === 0) return;
    const exposed = hits.filter(hit => hit.faceX <= handX + .02 * plan.height && hit.force > 0);
    const sum = exposed.reduce((value, hit) => value + hit.force, 0);
    const scale = Math.min(1, totalMass * target.gravity * power / Math.max(sum, 1e-12));
    for (const hit of exposed) {
      const amount = hit.force * scale * dt;
      assembly.applyImpulse(hit.id, {x: amount, y: 0, z: 0}, {x: hit.faceX, y: hit.y, z: hit.z});
      impulse += amount;
    }
    contacts = exposed.length;
  });
  return {
    get time() { return time; },
    get impulse() { return impulse; },
    get contacts() { return contacts; },
    get handX() { return handX; },
    dispose() {
      if (disposed) return;
      disposed = true;
      target.setLoadHook(null);
    },
  };
}
