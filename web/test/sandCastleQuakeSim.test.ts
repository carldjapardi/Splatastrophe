import { quakeFrameLimits } from '../src/playground/landmarkQuakeSim';
import { createSandCastleQuakeSim } from '../src/playground/sandCastleQuakeSim';
import { sandCastleLayout } from '../src/playground/sandCastlePhysics';
import { afterAll, expect, it } from 'vitest';

const sim = await createSandCastleQuakeSim();
afterAll(() => sim.dispose());

it('exposes one pose slot per clump and stays put until the ground moves', () => {
  expect(sim.chunkCount).toBe(sandCastleLayout.count);
  expect(sim.layout.chunks[0]?.pivot).toEqual(sandCastleLayout.clumps[0]?.position);
  sim.start(1);
  const rest = sim.poses();
  expect(rest).toHaveLength(sandCastleLayout.count);
  expect(rest[0]?.id).toBe('c0');
  expect(sim.firstBreak).toBe(Infinity);
  expect(sim.releaseTime.every((time) => time === 0)).toBe(true);
}, 120_000);

it('moves clump poses and can break joints during a shake', () => {
  sim.start(2);
  sim.advanceTo(1.6);
  const moved = sim.poses().some((pose, i) => {
    const rest = sim.layout.chunks[i]?.pivot;
    if (!rest) return false;
    const dx = pose.position[0] - rest[0];
    const dy = pose.position[1] - rest[1];
    const dz = pose.position[2] - rest[2];
    return dx * dx + dy * dy + dz * dz > 0.0025;
  });
  expect(moved || sim.firstBreak < Infinity).toBe(true);
  expect(sim.releaseTime.some((time) => time > 0) || sim.firstBreak < Infinity).toBe(true);
}, 120_000);

it('keeps a leftover frame and a 1 s tab stall within the frame budget', () => {
  sim.start(1);
  // 16 ms is less than the 1/60 s sand tick — the leftover that hung the old loop.
  const t0 = performance.now();
  sim.advanceTo(0.016, quakeFrameLimits);
  const frame16ms = performance.now() - t0;
  expect(frame16ms).toBeLessThan(100);
  expect(sim.lastSubsteps).toBeLessThanOrEqual(quakeFrameLimits.maxSubsteps);
  expect(sim.time).toBeCloseTo(0.016, 6);

  sim.start(1);
  const tTick = performance.now();
  sim.advanceTo(1 / 60, quakeFrameLimits);
  const frameTick = performance.now() - tTick;
  expect(frameTick).toBeLessThan(100);
  expect(sim.lastSubsteps).toBeGreaterThan(0);
  expect(sim.lastSubsteps).toBeLessThanOrEqual(quakeFrameLimits.maxSubsteps);

  const stalledFrom = sim.time;
  const tStall = performance.now();
  sim.advanceTo(stalledFrom + 1, quakeFrameLimits);
  const stallMs = performance.now() - tStall;
  expect(stallMs).toBeLessThan(100);
  expect(sim.lastSubsteps).toBeLessThanOrEqual(quakeFrameLimits.maxSubsteps);
  expect(sim.lastSubsteps).toBeGreaterThan(0);
  expect(sim.time).toBeCloseTo(stalledFrom + 1, 5);
}, 120_000);
