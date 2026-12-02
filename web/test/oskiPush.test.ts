import { describe, expect, it } from 'vitest';
import json from '../public/models/sather-tower-parts.json';
import { createStructuralQuakeSim, type StructuralLayoutJson } from '../src/playground/structuralQuakeSim';
import { attachOskiPush, oskiContactTime, oskiReleaseTime, planOskiPush, sampleOski } from '../src/playground/oskiPush';
import type { FloodTarget } from '../src/playground/floodPhysics';

const plan = {height: 10, faceX: -1, handY: .5, handZ: 6.4, radius: .55};

describe('Oski contact trajectory', () => {
  it('reaches the wall before pushing and releases without pulling', () => {
    expect(sampleOski(0, plan).handX).toBeLessThan(plan.faceX);
    expect(sampleOski(oskiContactTime, plan).handX).toBe(plan.faceX);
    expect(sampleOski(2, plan).handX).toBeGreaterThan(plan.faceX);
    expect(sampleOski(oskiReleaseTime, plan).contact).toBe(false);
    expect(sampleOski(5, plan).handX).toBeLessThan(plan.faceX);
    expect(sampleOski(NaN, plan)).toEqual(sampleOski(0, plan));
  });

  it('applies bounded lateral contact impulses only during the shove and detaches its hook', () => {
    let hook: ((dt: number) => void) | null = null;
    const impulses: {x: number; y: number; z: number}[] = [];
    const target = {
      gravity: 9.81, bodyIds: ['wall'],
      setLoadHook(value: typeof hook) { hook = value; },
      assembly: {
        getBody: () => ({id: 'wall', position: [0, 0, 6.4], rotation: [0, 0, 0, 1]}),
        bodyMass: () => 10,
        bodyHalfExtents: () => [1, 1, 1],
        bodyVelocity: () => [0, 0, 0],
        applyImpulse(_id: string, impulse: {x: number; y: number; z: number}) { impulses.push(impulse); },
      },
    } as unknown as FloodTarget;
    const push = attachOskiPush(target, plan, .5);
    const step = (count: number) => { for (let i = 0; i < count; i++) hook?.(1 / 120); };
    step(110);
    expect(impulses).toEqual([]);
    step(200);
    expect(impulses.length).toBeGreaterThan(0);
    expect(push.handX).toBe(plan.faceX);
    expect(impulses.every(v => v.x > 0 && v.x <= 10 * 9.81 * .5 / 120 + Number.EPSILON && v.y === 0 && v.z === 0)).toBe(true);
    step(240);
    const after = impulses.length;
    step(120);
    expect(impulses.length).toBe(after);
    expect(push.impulse).toBeGreaterThan(0);
    push.dispose();
    expect(hook).toBeNull();
  });

  it('leaves screened and out-of-reach bodies alone, and applies nothing at zero strength', () => {
    let hook: ((dt: number) => void) | null = null;
    const applied: string[] = [];
    const positions: Record<string, number[]> = {front: [0, 0, 6.4], behind: [1, 0, 6.4], low: [0, 0, 1], side: [0, 5, 6.4]};
    const target = {
      gravity: 9.81, bodyIds: Object.keys(positions),
      setLoadHook(value: typeof hook) { hook = value; },
      assembly: {
        getBody: (id: string) => ({id, position: positions[id], rotation: [0, 0, 0, 1]}),
        bodyMass: () => 10, bodyHalfExtents: () => [1, 1, 1], bodyVelocity: () => [0, 0, 0],
        applyImpulse(id: string) { applied.push(id); },
      },
    } as unknown as FloodTarget;
    const step = () => { for (let i = 0; i < 400; i++) hook?.(1 / 120); };
    const idle = attachOskiPush(target, plan, 0);
    step();
    expect(applied).toEqual([]);
    idle.dispose();
    const push = attachOskiPush(target, plan, 1);
    step();
    expect(new Set(applied)).toEqual(new Set(['front']));
    push.dispose();
  });
});

it.each([.1, .3, 1])('pushes the standing Sather chain at strength %s with stationary ground and resets deterministically', async (strength) => {
  const [lo, hi] = json.meansAabb;
  const base: [number, number, number] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]];
  const sim = await createStructuralQuakeSim(json as unknown as StructuralLayoutJson, {base, strength: 0});
  try {
    sim.setDrive('still');
    const target = sim as unknown as FloodTarget;
    const plan = planOskiPush(target, sim.layout.height)!;
    expect(plan).not.toBeNull();
    const rest = new Map(sim.poses().map(pose => [pose.id, [...pose.position]]));
    const push = attachOskiPush(target, plan, strength);
    let drift = 0;
    let roofDrift = 0;
    for (let f = 1; f <= 6 * 60; f++) {
      sim.advanceTo(f / 60);
      for (const pose of sim.poses()) drift = Math.max(drift, Math.abs(pose.position[0] - rest.get(pose.id)![0]) / sim.layout.height);
      roofDrift = Math.max(roofDrift, Math.abs(sim.pose('finial').position[0] - rest.get('finial')![0]) / sim.layout.height);
      expect(sim.groundDisplacement).toEqual([0, 0]);
      if (f === 50) expect(push.impulse).toBe(0);
    }
    expect(push.impulse).toBeGreaterThan(0);
    if (strength >= .3) expect(roofDrift).toBeGreaterThan(.03);
    expect(drift).toBeGreaterThan(.005);
    expect(sim.poses().every(pose => [...pose.position, ...pose.rotation].every(Number.isFinite))).toBe(true);
    push.dispose();
    sim.start(0);
    sim.setDrive('still');
    sim.advanceTo(2);
    expect(sim.events).toEqual([]);
    for (const pose of sim.poses()) expect(Math.abs(pose.position[0] - rest.get(pose.id)![0])).toBeLessThan(.001 * sim.layout.height);
  } finally {
    sim.dispose();
  }
}, 60_000);
