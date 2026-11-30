import { expect, it } from 'vitest';
import { createLandmarkQuakeSim, planLandmarkChunks, quakeFrameLimits, quakeMaterial } from '../src/playground/landmarkQuakeSim';

it('merges the 12×6×7 cell grid into 72 chunks with ground and neighbor joints', () => {
  const layout = planLandmarkChunks(0.5, 0.5, 1);
  expect(layout.chunks).toHaveLength(72);
  expect(layout.cellToChunk).toHaveLength(12 * 6 * 7);
  expect(new Set(layout.cellToChunk).size).toBe(72);
  expect(layout.joints.filter((joint) => joint.kind === 'ground')).toHaveLength(18);
  expect(layout.joints.filter((joint) => joint.kind === 'stack').length).toBeGreaterThan(40);
  expect(layout.joints.filter((joint) => joint.kind === 'side').length).toBeGreaterThan(80);
  // Real AABB extents, not a "one height wide" section.
  expect(layout.chunks[0].halfExtents[0]).toBeCloseTo(0.5 * (2 * 0.5 / 12) * 2, 5);
});

it('keeps a squat structure standing under mild shaking', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.6, halfDepth: 0.6, height: 0.4, strength: 0.1 });
  sim.advanceTo(4.8);
  expect(sim.groundedChunks().length).toBe(sim.chunkCount);
  expect(sim.firstBreak).toBe(Infinity);
  const dropped = sim.poses().filter((pose, i) => Math.abs(pose.position[2] - sim.layout.chunks[i].pivot[2]) > 0.08);
  expect(dropped).toHaveLength(0);
  sim.dispose();
});

it('tips a campanile-like leftover column under gravity once its neighbors are gone', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.08, halfDepth: 0.08, height: 1, strength: 0 });
  const column = new Set(
    sim.layout.chunks.filter((chunk) => chunk.x0 <= 1 && chunk.y0 <= 1).map((chunk) => chunk.id),
  );
  sim.keepOnlyJoints(sim.layout.joints.filter((joint) => {
    if (joint.kind === 'ground') return column.has(joint.bodyA);
    return column.has(joint.bodyA) && column.has(joint.bodyB);
  }).map((joint) => joint.id));
  sim.disableBodies(sim.layout.chunks.filter((chunk) => !column.has(chunk.id)).map((chunk) => chunk.id));
  sim.advanceTo(2.5);
  const groundedTop = sim.groundedChunks().filter((chunk) => chunk.pivot[2] > 0.55);
  expect(groundedTop).toHaveLength(0);
  const fallen = sim.poses().filter((pose, i) =>
    column.has(sim.layout.chunks[i].id) && sim.layout.chunks[i].pivot[2] > 0.45 && pose.position[2] < 0.4);
  expect(fallen.length).toBeGreaterThan(0);
  sim.dispose();
});

it('does not leave a full-height standing core on a thin tower after a strong earthquake', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.08, halfDepth: 0.08, height: 1, strength: 1 });
  expect(sim.chunkCount).toBe(72);
  sim.advanceTo(6);
  const grounded = sim.groundedChunks();
  expect(grounded.filter((chunk) => chunk.pivot[2] > 0.55)).toHaveLength(0);
  // No standing needle: most of the upper half ends well below its rest height.
  const upper = sim.poses().filter((_, i) => sim.layout.chunks[i].pivot[2] > 0.55);
  const fallen = upper.filter((pose, i) => pose.position[2] < 0.5);
  expect(fallen.length).toBeGreaterThan(upper.length / 2);
  expect(Number.isFinite(sim.firstBreak)).toBe(true);
  sim.dispose();
});


/**
 * The pre-fix advanceTo loop called step(remainder) until time reached
 * the target, but step() dropped any remainder smaller than the 1/120 s
 * tick and never advanced `time`. A 16 ms frame (or any leftover < tick)
 * spun forever on the main thread and froze the tab.
 */
function oldAdvanceToHangs(elapsed: number, startTime = 0) {
  const sub = quakeMaterial.fixedTimestep;
  let time = startTime;
  let calls = 0;
  const step = (dt: number) => {
    let left = Math.min(Number.isFinite(dt) ? Math.max(0, dt) : 0, 0.05);
    let guard = 0;
    while (left >= sub - 1e-12 && guard < 4) {
      time += sub;
      left -= sub;
      guard += 1;
    }
    return guard;
  };
  while (time < elapsed - 1e-10) {
    const progressed = step(Math.min(0.05, elapsed - time));
    calls += 1;
    if (progressed === 0) return { hung: true, calls, time };
    if (calls > 100_000) return { hung: true, calls, time };
  }
  return { hung: false, calls, time };
}

it('identifies the old catch-up loop hanging on a 16 ms frame and a leftover tick', () => {
  // 16 ms is not an integer number of 1/120 s ticks, so the leftover
  // remainder spun forever. Exact 1/60 s would not, which is why the
  // hang showed up as soon as a real rAF delta drifted.
  const frame = oldAdvanceToHangs(0.016);
  expect(frame.hung).toBe(true);
  const leftover = oldAdvanceToHangs(1 / 120 + 0.001, 1 / 120);
  expect(leftover.hung).toBe(true);
});

it('keeps a 16 ms frame and a 1 s tab stall within the frame budget', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.08, halfDepth: 0.08, height: 1, strength: 1 });
  // Warm the WASM heap so the measured frames are representative of playback.
  sim.advanceTo(1 / 60, quakeFrameLimits);
  sim.start();

  // 16 ms is not an integer number of 1/120 s ticks — the case that hung.
  const t0 = performance.now();
  sim.advanceTo(0.016, quakeFrameLimits);
  const frame16ms = performance.now() - t0;
  expect(frame16ms).toBeLessThan(100);
  expect(sim.lastSubsteps).toBeGreaterThan(0);
  expect(sim.lastSubsteps).toBeLessThanOrEqual(quakeFrameLimits.maxSubsteps);
  expect(sim.time).toBeCloseTo(0.016, 6);

  const t1 = performance.now();
  sim.advanceTo(0.032, quakeFrameLimits);
  const frame32ms = performance.now() - t1;
  expect(frame32ms).toBeLessThan(100);
  expect(sim.lastSubsteps).toBeLessThanOrEqual(quakeFrameLimits.maxSubsteps);
  expect(sim.time).toBeCloseTo(0.032, 6);

  const stalledFrom = sim.time;
  const tStall = performance.now();
  sim.advanceTo(stalledFrom + 1, quakeFrameLimits);
  const stallMs = performance.now() - tStall;
  expect(stallMs).toBeLessThan(100);
  expect(sim.lastSubsteps).toBeLessThanOrEqual(quakeFrameLimits.maxSubsteps);
  expect(sim.lastSubsteps).toBeGreaterThan(0);
  // The clock snaps to the target so later frames do not keep catching up.
  expect(sim.time).toBeCloseTo(stalledFrom + 1, 5);

  console.log(JSON.stringify({
    before: 'old advanceTo never returned on a 16 ms frame (infinite loop)',
    after: { frame16ms, frame32ms, stallMs, lastSubsteps: sim.lastSubsteps, lastStepMs: sim.lastStepMs },
  }));

  sim.dispose();
}, 20_000);
