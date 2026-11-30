import { expect, it } from 'vitest';
import { createBreakableAssembly } from '../src/physics';
import { createLandmarkQuakeSim } from '../src/playground/landmarkQuakeSim';
import {
  assemblyCenterOfMass,
  blastFalloff,
  centerOfMass,
  dampenUpwardBounce,
  meteorDuration,
  meteorFlash,
  meteorImpactTime,
  meteorPosition,
  meteorStatus,
  normalize,
  planMeteorFlight,
  planMeteorStrike,
} from '../src/playground/meteorStrike';

it('puts the mass center at the weighted average and ignores massless bodies', () => {
  expect(centerOfMass([
    { mass: 1, position: [0, 0, 0] },
    { mass: 3, position: [4, 0, 0] },
  ])).toEqual([3, 0, 0]);
  expect(centerOfMass([
    { mass: 0, position: [10, 10, 10] },
    { mass: 2, position: [1, 2, 3] },
  ])).toEqual([1, 2, 3]);
});

it('uses a soft squared falloff that is 1 at the origin and 0 at the radius', () => {
  expect(blastFalloff(0, 4)).toBe(1);
  expect(blastFalloff(2, 4)).toBeCloseTo(0.25, 8);
  expect(blastFalloff(4, 4)).toBe(0);
  expect(blastFalloff(5, 4)).toBe(0);
  expect(blastFalloff(1, 0)).toBe(0);
});

it('flies along a straight path that hits the mass center at the impact time', () => {
  const com = [1, -2, 5] as const;
  const flight = planMeteorFlight(com, 4, { direction: [0, 0, -1], impactTime: 1, standoff: 8 });
  expect(flight.speed).toBe(8);
  const start = meteorPosition(flight, 0);
  expect(start.impacted).toBe(false);
  expect(start.position[0]).toBeCloseTo(1, 8);
  expect(start.position[1]).toBeCloseTo(-2, 8);
  expect(start.position[2]).toBeCloseTo(13, 8);
  const hit = meteorPosition(flight, 1);
  expect(hit.impacted).toBe(true);
  expect(hit.position[0]).toBeCloseTo(com[0], 8);
  expect(hit.position[1]).toBeCloseTo(com[1], 8);
  expect(hit.position[2]).toBeCloseTo(com[2], 8);
  expect(meteorFlash(0.5, 1)).toBe(0);
  expect(meteorFlash(1, 1)).toBeGreaterThan(0.9);
  expect(meteorFlash(2, 1)).toBe(0);
});

it('reports inbound, impact, settling, and completion status', () => {
  expect(meteorStatus(0)).toMatch(/incoming/i);
  expect(meteorStatus(meteorImpactTime)).toMatch(/Impact/);
  expect(meteorStatus(meteorImpactTime + 1.2, meteorImpactTime, meteorDuration, meteorImpactTime)).toMatch(/breaking|settling/i);
  expect(meteorStatus(meteorDuration)).toMatch(/complete/i);
});

it('kills small upward hops after ground contact and leaves falling speeds alone', () => {
  expect(dampenUpwardBounce(2, false, 0.08)).toBe(2);
  expect(dampenUpwardBounce(-3, true, 0.08)).toBe(-3);
  expect(dampenUpwardBounce(0.3, true, 0.08, 0.4)).toBe(0);
  expect(dampenUpwardBounce(8, true, 0.08, 0.4)).toBeCloseTo(0.64, 8);
});

it('normalizes a zero vector to a downward default', () => {
  expect(normalize([0, 0, 0])).toEqual([0, 0, -1]);
  const unit = normalize([3, 0, 4]);
  expect(Math.hypot(...unit)).toBeCloseTo(1, 8);
});

it('damps a grounded upward bounce so a block does not hop high', async () => {
  const assembly = await createBreakableAssembly({
    gravity: [0, 0, -8],
    density: 600,
    friction: 0.9,
    restitution: 0.8,
    linearDamping: 0,
    angularDamping: 0,
    fixedTimestep: 1 / 120,
    groundHalfExtents: [4, 4, 0.25],
    bodies: [{ id: 'block', halfExtents: [0.15, 0.15, 0.15], position: [0, 0, 0.16] }],
    joints: [],
  });
  const mass = assembly.bodyMass('block');
  assembly.applyImpulse('block', { x: 0, y: 0, z: mass * 6 });
  for (let i = 0; i < 180; i++) {
    assembly.step(1 / 120);
    assembly.dampenGroundBounce(0, 0.08, 0.08);
  }
  const z = assembly.getBody('block').position[2];
  expect(z).toBeGreaterThan(0.1);
  expect(z).toBeLessThan(0.8);
  assembly.dispose();
});

it('breaks nearby joints, shoves the structure at its mass center, and keeps debris bounded', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.22, halfDepth: 0.22, height: 1, strength: 0 });
  const intact = sim.jointsIntact();
  expect(intact).toBeGreaterThan(20);
  sim.setDrive('still');
  sim.advanceTo(0.8);
  expect(sim.jointsIntact()).toBe(intact);
  expect(sim.firstBreak).toBe(Infinity);
  const com = sim.centerOfMass();
  expect(com[2]).toBeGreaterThan(0.2);
  expect(com[2]).toBeLessThan(0.9);
  const fromAssembly = assemblyCenterOfMass(sim.assembly);
  expect(fromAssembly[0]).toBeCloseTo(com[0], 6);
  const plan = planMeteorStrike(sim.assembly, {
    height: 1, halfWidth: 0.22, halfDepth: 0.22, gravity: sim.gravity,
  });
  expect(plan.peakImpulse).toBeGreaterThan(0);
  expect(plan.blastRadius).toBeGreaterThan(0.2);
  const result = sim.applyMeteorStrike();
  expect(result.broken.length).toBeGreaterThan(0);
  expect(sim.jointsIntact()).toBeLessThan(intact);
  expect(result.applied.length).toBeGreaterThan(0);
  expect(Math.hypot(result.com[0] - com[0], result.com[1] - com[1], result.com[2] - com[2])).toBeLessThan(0.05);
  sim.advanceTo(2.8);
  const poses = sim.poses();
  const moved = poses.filter((pose, i) => {
    const rest = sim.layout.chunks[i].pivot;
    return Math.hypot(pose.position[0] - rest[0], pose.position[1] - rest[1], pose.position[2] - rest[2]) > 0.12;
  });
  expect(moved.length).toBeGreaterThan(0);
  for (const pose of poses) {
    expect(pose.position.every(Number.isFinite)).toBe(true);
    expect(Math.abs(pose.position[0])).toBeLessThan(6);
    expect(Math.abs(pose.position[1])).toBeLessThan(6);
    expect(pose.position[2]).toBeGreaterThan(-1.2);
    expect(pose.position[2]).toBeLessThan(4);
    const v = sim.assembly.bodyVelocity(pose.id);
    expect(Math.hypot(...v)).toBeLessThan(plan.maxLinear + 1e-6);
  }
  const fallen = poses.filter((pose, i) => sim.layout.chunks[i].pivot[2] > 0.55 && pose.position[2] < 0.55);
  expect(fallen.length).toBeGreaterThan(0);
  sim.dispose();
});
