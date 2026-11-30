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
}, 120_000);
