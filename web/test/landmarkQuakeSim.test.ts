import { expect, it } from 'vitest';
import { createLandmarkQuakeSim, planLandmarkChunks } from '../src/playground/landmarkQuakeSim';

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
  expect(sim.lastStepMs).toBeLessThan(40);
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
  expect(sim.lastStepMs).toBeLessThan(40);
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
  expect(sim.lastStepMs).toBeLessThan(40);
  sim.dispose();
});
