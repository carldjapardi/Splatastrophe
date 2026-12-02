import { describe, expect, it } from 'vitest';
import json from '../public/models/sather-tower-parts.json';
import cat from '../public/models/giant-cat.json';
import { createStructuralQuakeSim, type StructuralLayoutJson } from '../src/playground/structuralQuakeSim';
import {
  attachCatSwipe, catPawPose, catDefaultSwipe, catSwipeOptions, catSwipeStart, planCatSwipe, sampleCatPaw, type GiantCatModel,
} from '../src/playground/catSwipe';
import type { FloodTarget } from '../src/playground/floodPhysics';
import { rotate } from '../src/physics/math';

const model = cat as unknown as GiantCatModel;

describe('giant cat paw trajectory', () => {
  it('rests, raises the paw outward, bats inward and lowers it again', () => {
    expect(sampleCatPaw(0).pitch).toBe(0);
    const seconds = catDefaultSwipe;
    expect(sampleCatPaw(catSwipeStart, seconds).swing).toBeLessThan(0);
    expect(sampleCatPaw(catSwipeStart + seconds, seconds).swing).toBeGreaterThan(0);
    expect(sampleCatPaw(20, seconds).pitch).toBeCloseTo(0);
    expect(sampleCatPaw(NaN, seconds)).toEqual(sampleCatPaw(0, seconds));
    expect(sampleCatPaw(1, seconds).contact).toBe(false);
    expect(sampleCatPaw(catSwipeStart + seconds / 2, seconds).contact).toBe(true);
  });

  it('ships both splat assets and convex collider hulls', () => {
    expect(model.assets.body).toMatch(/^models\/giant-cat-body-[0-9a-f]{12}\.sog$/);
    expect(model.assets.paw).toMatch(/^models\/giant-cat-paw-[0-9a-f]{12}\.sog$/);
    for (const hull of Object.values(model.hulls)) expect(hull.length % 3).toBe(0);
  });
});

it.each([...catSwipeOptions])('swats the standing Sather chain with a %s s swipe and resets cleanly', async (seconds) => {
  const [lo, hi] = json.meansAabb;
  const base: [number, number, number] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]];
  const sim = await createStructuralQuakeSim(json as unknown as StructuralLayoutJson, {base, strength: 0});
  try {
    sim.setDrive('still');
    const target = sim as unknown as FloodTarget;
    const plan = planCatSwipe(target, sim.layout.height, model, seconds)!;
    expect(plan).not.toBeNull();
    // The paw reaches the building's centre line at the belfry, and the body hull stays clear of it.
    const mid = catPawPose(plan, catSwipeStart + plan.swipe / 2).tip;
    // While it rises the paw stays clear of the building's side.
    for (let t = 0; t < catSwipeStart; t += .05) {
      const tip = catPawPose(plan, t).tip;
      expect(Math.abs(tip[1]) > .2 * sim.layout.height || tip[2] < .3 * sim.layout.height || tip[0] < -.25 * sim.layout.height).toBe(true);
    }
    expect(mid[2] / sim.layout.height).toBeGreaterThan(.55);
    expect(mid[2] / sim.layout.height).toBeLessThan(.95);
    const front = Math.max(...Object.values(model.hulls).flatMap(points => {
      const out: number[] = [];
      for (let i = 0; i < points.length; i += 3) {
        const p = rotate(plan.rotation, [points[i] * plan.size, points[i + 1] * plan.size, points[i + 2] * plan.size]);
        if (p[2] < sim.layout.height) out.push(plan.origin[0] + p[0]);
      }
      return out;
    }));
    const towerBack = Math.min(...target.bodyIds.map(id => target.assembly.getBody(id).position[0] - target.assembly.bodyHalfExtents(id)[0]));
    expect(front).toBeLessThan(towerBack);
    const rest = new Map(sim.poses().map(pose => [pose.id, [...pose.position]]));
    const swipe = attachCatSwipe(target, plan, model);
    let drift = 0;
    for (let f = 1; f <= 10 * 60; f++) {
      sim.advanceTo(f / 60);
      for (const pose of sim.poses()) drift = Math.max(drift, Math.abs(pose.position[1] - rest.get(pose.id)![1]) / sim.layout.height);
      if (f === 60) expect(swipe.impulse).toBe(0);
    }
    if ('stats' in sim) {
      const stats = sim.stats();
      console.log(`cat swipe ${seconds} s: impulse ${swipe.impulse.toExponential(2)} drift ${drift.toFixed(3)} released ${stats.released}/${stats.bodies} broken ${stats.brokenBonds}`);
      expect(stats.released).toBeGreaterThan(0);
    }
    expect(swipe.impulse).toBeGreaterThan(0);
    expect(drift).toBeGreaterThan(.005);
    expect(sim.poses().every(pose => [...pose.position, ...pose.rotation].every(Number.isFinite))).toBe(true);
    swipe.dispose();
    sim.start(0);
    sim.setDrive('still');
    sim.advanceTo(2);
    expect(sim.events).toEqual([]);
  } finally {
    sim.dispose();
  }
}, 120_000);
