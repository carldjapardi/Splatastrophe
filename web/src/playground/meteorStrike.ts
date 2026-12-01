/**
 * Meteor-strike helpers: a kinematic inbound projectile aimed at a landmark's
 * mass center, a radial blast that opens nearby joints, a continuous plow that
 * shoves overlapping pieces out of the way, and clamps so debris cannot fly
 * off to infinity or bounce unnaturally high.
 *
 * The meteor itself has effectively infinite mass and momentum: it does not
 * slow, stop, or bounce when it hits the building. It travels at constant
 * speed through the structure, into the ground, and only fades once it is
 * well past the landmark.
 *
 * Visual flight and PlayCanvas objects live in meteorVisual.ts. The
 * playground sims call applyMeteorImpact() at first contact and
 * stepMeteorPlow() as the meteor continues along its path.
 */
import type { BodyState, JointState } from '../physics';

export type Vec3 = readonly [number, number, number];
export type PhysicsDrive = 'quake' | 'still';

/** Inbound direction in the landmark frame (z up): from the upper-right sky. */
export const METEOR_DIRECTION: [number, number, number] = normalize([0.58, 0.36, -0.73]);

export const meteorImpactTime = 0.9;
export const meteorDuration = 8.5;
export const meteorGroundRestitution = 0.08;
/** Seconds to fade once the meteor is well past the building / into the ground. */
export const meteorFadeDuration = 1.25;
/** Molten / fireball body light: #ff7a1a. */
export const METEOR_ORANGE: [number, number, number] = [1, 0x7a / 255, 0x1a / 255];
/** Hotter yellow-orange core of the fireball. */
export const METEOR_CORE: [number, number, number] = [1, 0.82, 0.28];
/** PlayCanvas omni lamp: glow and impact-flash coefficients, kept below saturation. */
export const METEOR_LAMP_GLOW = 1.2;
export const METEOR_LAMP_FLASH = 2.8;
/** Splat-shader intensity coefficients (added onto albedo, orange-tinted). */
export const METEOR_SHADER_GLOW = 0.45;
export const METEOR_SHADER_FLASH = 0.7;

export interface MeteorExtents {
  height: number;
  halfWidth: number;
  halfDepth: number;
  /** Scene-unit gravity magnitude (positive). */
  gravity: number;
  /** World z of the ground top in assembly space. Default 0. */
  groundTop?: number;
}

export interface MeteorFlight {
  com: [number, number, number];
  direction: [number, number, number];
  impactTime: number;
  duration: number;
  speed: number;
  standoff: number;
  radius: number;
  /** Path length past the mass center before the meteor begins to fade. */
  fadeDistance: number;
  fadeDuration: number;
}

export interface MeteorPlan {
  flight: MeteorFlight;
  peakImpulse: number;
  blastRadius: number;
  breakThreshold: number;
  maxLinear: number;
  maxAngular: number;
  totalMass: number;
}

export interface MeteorImpactHit {
  bodyId: string;
  impulse: number;
  distance: number;
}

export interface MeteorImpactResult {
  com: [number, number, number];
  applied: MeteorImpactHit[];
  broken: string[];
  activated: string[];
}

export interface MeteorAssembly {
  getBodies(): BodyState[];
  bodyMass(id: string): number;
  bodyHalfExtents?(id: string): readonly [number, number, number];
  getJoints(): JointState[];
  breakJoint(id: string): boolean;
  applyImpulse(id: string, impulse: { x: number; y: number; z: number }, point?: { x: number; y: number; z: number }): void;
  bodyVelocity?(id: string): [number, number, number];
  activateBody?(id: string): boolean;
  clampMotion(maxLinear: number, maxAngular: number, minZ?: number): number;
  dampenGroundBounce?(groundTop: number, restitution: number, contactSlack: number): number;
}

export function hypot3(x: number, y: number, z: number) {
  return Math.hypot(x, y, z);
}

export function normalize(value: Vec3): [number, number, number] {
  const len = hypot3(value[0], value[1], value[2]);
  if (len < 1e-10) return [0, 0, -1];
  return [value[0] / len, value[1] / len, value[2] / len];
}

/**
 * Smooth radial falloff: 1 at the impact point, 0 at `radius`.
 * Uses a squared profile so the core is punchy and the edge soft.
 */
export function blastFalloff(distance: number, radius: number): number {
  if (!(radius > 0) || distance >= radius) return 0;
  const t = Math.max(0, 1 - distance / radius);
  return t * t;
}

export function centerOfMass(bodies: readonly { mass: number; position: Vec3 }[]): [number, number, number] {
  let mass = 0, x = 0, y = 0, z = 0;
  for (const body of bodies) {
    if (!(body.mass > 0) || body.position.some((value) => !Number.isFinite(value))) continue;
    mass += body.mass;
    x += body.mass * body.position[0];
    y += body.mass * body.position[1];
    z += body.mass * body.position[2];
  }
  if (mass <= 0) {
    if (!bodies.length) return [0, 0, 0];
    const inv = 1 / bodies.length;
    return [
      bodies.reduce((sum, body) => sum + body.position[0], 0) * inv,
      bodies.reduce((sum, body) => sum + body.position[1], 0) * inv,
      bodies.reduce((sum, body) => sum + body.position[2], 0) * inv,
    ];
  }
  return [x / mass, y / mass, z / mass];
}

export function assemblyMasses(assembly: Pick<MeteorAssembly, 'getBodies' | 'bodyMass'>) {
  return assembly.getBodies().map((body) => ({
    id: body.id,
    position: body.position,
    mass: Math.max(0, assembly.bodyMass(body.id)),
  }));
}

export function assemblyCenterOfMass(assembly: Pick<MeteorAssembly, 'getBodies' | 'bodyMass'>): [number, number, number] {
  return centerOfMass(assemblyMasses(assembly));
}

export function meteorFadeDistance(com: Vec3, direction: Vec3, height: number): number {
  // Continue past the mass center, through the lower structure, and into the ground
  // before fading. Use the downward component so a shallow inbound angle still
  // travels well past the building footprint.
  const downward = Math.max(-direction[2], 0.2);
  return (Math.max(com[2], 0) + 0.45 * Math.max(height, 0.001)) / downward;
}

export function planMeteorFlight(com: Vec3, height: number, overrides: Partial<MeteorFlight> = {}): MeteorFlight {
  const direction = normalize(overrides.direction ?? METEOR_DIRECTION);
  const impactTime = overrides.impactTime ?? meteorImpactTime;
  const duration = overrides.duration ?? meteorDuration;
  const span = Math.max(height, 0.001);
  const standoff = overrides.standoff ?? 2.6 * span;
  const speed = overrides.speed ?? standoff / Math.max(impactTime, 0.05);
  const radius = overrides.radius ?? 0.07 * span;
  const fadeDistance = overrides.fadeDistance ?? meteorFadeDistance(com, direction, span);
  const fadeDuration = overrides.fadeDuration ?? meteorFadeDuration;
  return {
    com: [com[0], com[1], com[2]],
    direction,
    impactTime,
    duration,
    speed,
    standoff,
    radius,
    fadeDistance,
    fadeDuration,
  };
}

export function planMeteorStrike(
  assembly: Pick<MeteorAssembly, 'getBodies' | 'bodyMass'>,
  extents: MeteorExtents,
  overrides: Partial<MeteorFlight> = {},
): MeteorPlan {
  const masses = assemblyMasses(assembly);
  const totalMass = masses.reduce((sum, body) => sum + body.mass, 0);
  const com = centerOfMass(masses);
  const flight = planMeteorFlight(com, extents.height, overrides);
  const reach = Math.hypot(extents.halfWidth, extents.halfDepth, 0.35 * extents.height);
  const blastRadius = Math.max(0.28 * extents.height, 0.85 * reach);
  // Impact blast only. The meteor itself is treated as kinematic (infinite mass)
  // and does not lose speed; leftover inbound momentum is applied as a one-shot
  // shock so nearby pieces start moving at contact.
  const meteorMass = Math.max(totalMass, 1e-3) * 0.45;
  const peakImpulse = meteorMass * flight.speed;
  const gravity = Math.max(extents.gravity, 1e-6);
  const maxLinear = 4 * Math.sqrt(2 * gravity * Math.max(extents.height, 0.01));
  return {
    flight,
    peakImpulse,
    blastRadius,
    breakThreshold: 0.18,
    maxLinear,
    maxAngular: 25,
    totalMass,
  };
}

export function meteorLampIntensity(glow: number, flash: number) {
  return METEOR_LAMP_GLOW * glow + METEOR_LAMP_FLASH * flash;
}

export function meteorShaderIntensity(glow: number, flash: number) {
  return METEOR_SHADER_GLOW * glow + METEOR_SHADER_FLASH * flash;
}

export function meteorPosition(flight: MeteorFlight, time: number): {
  position: [number, number, number];
  impacted: boolean;
  glow: number;
  visible: boolean;
} {
  const t = Number.isFinite(time) ? Math.max(0, time) : 0;
  const { com, direction, impactTime, speed, fadeDistance, fadeDuration } = flight;
  if (t >= impactTime) {
    // Infinite momentum: keep the inbound speed after contact and continue
    // along the same straight trajectory through the building and into the ground.
    const traveled = (t - impactTime) * speed;
    const fadeAfter = fadeDistance ?? meteorFadeDistance(com, direction, flight.standoff / 2.6);
    const fadeFor = fadeDuration ?? meteorFadeDuration;
    const fade = traveled <= fadeAfter
      ? 1
      : Math.max(0, 1 - (traveled - fadeAfter) / Math.max(speed * fadeFor, 1e-6));
    return {
      position: [com[0] + direction[0] * traveled, com[1] + direction[1] * traveled, com[2] + direction[2] * traveled],
      impacted: true,
      glow: traveled <= fadeAfter ? 1 : fade,
      visible: fade > 0.02,
    };
  }
  const remaining = (impactTime - t) * speed;
  const approach = 1 - remaining / Math.max(flight.standoff, 1e-6);
  return {
    position: [com[0] - direction[0] * remaining, com[1] - direction[1] * remaining, com[2] - direction[2] * remaining],
    impacted: false,
    glow: 0.45 + 0.55 * Math.max(0, approach),
    visible: true,
  };
}

export function meteorFlash(time: number, impactTime = meteorImpactTime): number {
  if (time < impactTime) return 0;
  const age = time - impactTime;
  if (age >= 0.55) return 0;
  return Math.exp(-age * 7) * (1 - age / 0.55);
}

export function meteorStatus(time: number, impactTime = meteorImpactTime, duration = meteorDuration, firstBreak = Infinity) {
  if (time >= duration) return 'Meteor strike complete. Replay or reset motion.';
  if (time < impactTime) return 'Meteor incoming…';
  if (time < impactTime + 0.45) return 'Impact!';
  if (time < Math.max(impactTime + 2.2, Number.isFinite(firstBreak) ? firstBreak + 2 : 0)) return 'Building breaking apart…';
  return 'Debris settling…';
}

export function jointMidpoint(
  joint: JointState,
  poses: Map<string, BodyState>,
  ground = [0, 0, 0] as Vec3,
): [number, number, number] | null {
  const a = joint.bodyA === '__ground__' ? { position: ground } : poses.get(joint.bodyA);
  const b = joint.bodyB === '__ground__' ? { position: ground } : poses.get(joint.bodyB);
  if (!a || !b) return null;
  return [
    0.5 * (a.position[0] + b.position[0]),
    0.5 * (a.position[1] + b.position[1]),
    0.5 * (a.position[2] + b.position[2]),
  ];
}

/**
 * Break joints inside the blast, then punch every nearby body with a
 * radial impulse plus the inbound momentum of the meteor.
 */
export function applyMeteorImpact(
  assembly: MeteorAssembly,
  plan: MeteorPlan,
  hooks?: { breakJoints?: (ids: string[]) => string[] | number },
): MeteorImpactResult {
  const masses = assemblyMasses(assembly);
  const poses = new Map(assembly.getBodies().map((body) => [body.id, body]));
  const com = plan.flight.com;
  const dir = plan.flight.direction;
  const activated: string[] = [];
  const candidates: string[] = [];

  for (const joint of assembly.getJoints()) {
    if (!joint.intact) continue;
    const mid = jointMidpoint(joint, poses, [com[0], com[1], 0]);
    if (!mid) continue;
    const distance = hypot3(mid[0] - com[0], mid[1] - com[1], mid[2] - com[2]);
    if (blastFalloff(distance, plan.blastRadius) < plan.breakThreshold) continue;
    candidates.push(joint.id);
  }
  let broken: string[] = [];
  if (hooks?.breakJoints) {
    const result = hooks.breakJoints(candidates);
    broken = typeof result === 'number'
      ? candidates.filter((id) => !assembly.getJoints().find((joint) => joint.id === id)?.intact)
      : result;
  } else {
    broken = candidates.filter((id) => assembly.breakJoint(id));
  }

  const applied: MeteorImpactHit[] = [];
  const reach = plan.blastRadius * 1.35;
  for (const body of masses) {
    const dx = body.position[0] - com[0];
    const dy = body.position[1] - com[1];
    const dz = body.position[2] - com[2];
    const distance = hypot3(dx, dy, dz);
    if (distance > reach) continue;
    if (assembly.activateBody?.(body.id)) activated.push(body.id);
    const falloff = Math.max(blastFalloff(distance, plan.blastRadius), distance <= 1e-5 ? 1 : 0);
    // A body sitting on the aim point still gets the inbound punch.
    const radial = distance > 1e-5 ? [dx / distance, dy / distance, dz / distance] : dir;
    const mass = assembly.bodyMass(body.id);
    const weight = mass / Math.max(plan.totalMass, 1e-6);
    if (!(mass > 0) || !(weight > 0) || falloff <= 0) continue;
    const inbound = 0.72 * falloff + 0.15;
    const radialShare = 0.55 * falloff;
    const ix = (dir[0] * inbound + radial[0] * radialShare) * plan.peakImpulse * weight;
    const iy = (dir[1] * inbound + radial[1] * radialShare) * plan.peakImpulse * weight;
    const iz = (dir[2] * inbound + radial[2] * radialShare) * plan.peakImpulse * weight;
    if (!(Math.abs(ix) + Math.abs(iy) + Math.abs(iz) > 0)) continue;
    assembly.applyImpulse(body.id, { x: ix, y: iy, z: iz }, { x: body.position[0], y: body.position[1], z: body.position[2] });
    applied.push({ bodyId: body.id, impulse: hypot3(ix, iy, iz), distance });
  }

  assembly.clampMotion(plan.maxLinear, plan.maxAngular, -(plan.flight.com[2] + plan.blastRadius));
  return { com: [com[0], com[1], com[2]], applied, broken, activated };
}

/**
 * Kinematic plow: the meteor keeps its inbound speed (infinite mass) and
 * shoves any overlapping body up to that speed along the trajectory, breaking
 * joints it cuts through. Call this each physics step after impact, while the
 * meteor is still visible.
 */
export function applyMeteorPlow(
  assembly: MeteorAssembly,
  plan: MeteorPlan,
  position: Vec3,
  hooks?: { breakJoints?: (ids: string[]) => string[] | number },
): Pick<MeteorImpactResult, 'applied' | 'broken' | 'activated'> {
  const dir = plan.flight.direction;
  const radius = Math.max(plan.flight.radius, 1e-4);
  const speed = plan.flight.speed;
  const poses = new Map(assembly.getBodies().map((body) => [body.id, body]));
  const masses = assemblyMasses(assembly);
  const activated: string[] = [];
  const candidates: string[] = [];
  const plowRadius = radius * 2.4;

  for (const joint of assembly.getJoints()) {
    if (!joint.intact) continue;
    const mid = jointMidpoint(joint, poses, [plan.flight.com[0], plan.flight.com[1], 0]);
    if (!mid) continue;
    if (hypot3(mid[0] - position[0], mid[1] - position[1], mid[2] - position[2]) > plowRadius) continue;
    candidates.push(joint.id);
  }
  let broken: string[] = [];
  if (hooks?.breakJoints) {
    const result = hooks.breakJoints(candidates);
    broken = typeof result === 'number'
      ? candidates.filter((id) => !assembly.getJoints().find((joint) => joint.id === id)?.intact)
      : result;
  } else {
    broken = candidates.filter((id) => assembly.breakJoint(id));
  }

  const applied: MeteorImpactHit[] = [];
  for (const body of masses) {
    const half = assembly.bodyHalfExtents?.(body.id);
    const extent = half ? hypot3(half[0], half[1], half[2]) : radius;
    const contact = radius + extent;
    const dx = body.position[0] - position[0];
    const dy = body.position[1] - position[1];
    const dz = body.position[2] - position[2];
    const distance = hypot3(dx, dy, dz);
    if (distance > contact) continue;
    if (assembly.activateBody?.(body.id)) activated.push(body.id);
    const mass = assembly.bodyMass(body.id);
    if (!(mass > 0)) continue;
    const velocity = assembly.bodyVelocity?.(body.id) ?? [0, 0, 0];
    const along = velocity[0] * dir[0] + velocity[1] * dir[1] + velocity[2] * dir[2];
    // Infinite-mass contact: raise the inbound component to the meteor's speed,
    // but never past the debris clamp so a long plow cannot launch pieces away.
    const catchUp = Math.max(0, Math.min(speed, plan.maxLinear) - along);
    const radial = distance > 1e-5 ? [dx / distance, dy / distance, dz / distance] : dir;
    const overlap = (contact - distance) / contact;
    const outward = 0.35 * speed * overlap;
    const ix = (dir[0] * catchUp + radial[0] * outward) * mass;
    const iy = (dir[1] * catchUp + radial[1] * outward) * mass;
    const iz = (dir[2] * catchUp + radial[2] * outward) * mass;
    if (!(Math.abs(ix) + Math.abs(iy) + Math.abs(iz) > 0)) continue;
    assembly.applyImpulse(body.id, { x: ix, y: iy, z: iz }, { x: body.position[0], y: body.position[1], z: body.position[2] });
    applied.push({ bodyId: body.id, impulse: hypot3(ix, iy, iz), distance });
  }
  if (applied.length || broken.length) {
    assembly.clampMotion(plan.maxLinear, plan.maxAngular, -(plan.flight.com[2] + plan.blastRadius));
  }
  return { applied, broken, activated };
}

/** Apply the plow at the meteor's current point on the flight path, if it is in contact. */
export function stepMeteorPlow(
  assembly: MeteorAssembly,
  plan: MeteorPlan,
  time: number,
  hooks?: { breakJoints?: (ids: string[]) => string[] | number },
): Pick<MeteorImpactResult, 'applied' | 'broken' | 'activated'> | null {
  const sample = meteorPosition(plan.flight, time);
  if (!sample.impacted || !sample.visible) return null;
  // Once the meteor is below grade it embeds; keep drawing it, but stop shoving.
  if (sample.position[2] < -plan.flight.radius) return null;
  return applyMeteorPlow(assembly, plan, sample.position, hooks);
}

/** Reduce leftover upward speed after a ground contact so debris does not hop. */
export function dampenUpwardBounce(vz: number, onGround: boolean, restitution = meteorGroundRestitution, hopCutoff = 0.4): number {
  if (!onGround || vz <= 0) return vz;
  const damped = vz * Math.min(Math.max(0, restitution), 1);
  return damped < hopCutoff ? 0 : damped;
}

export function hasMeteorPhysics(physics: unknown): physics is MeteorCapableSim {
  return !!physics
    && typeof (physics as MeteorCapableSim).setDrive === 'function'
    && typeof (physics as MeteorCapableSim).applyMeteorStrike === 'function'
    && typeof (physics as MeteorCapableSim).centerOfMass === 'function';
}

export interface MeteorCapableSim {
  setDrive(drive: PhysicsDrive): void;
  applyMeteorStrike(): MeteorImpactResult;
  centerOfMass(): [number, number, number];
  readonly firstBreak: number;
}
