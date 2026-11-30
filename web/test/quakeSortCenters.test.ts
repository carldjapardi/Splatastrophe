import { BoundingBox, Mat4, Quat, Vec3 } from 'playcanvas';
import type { GSplatComponent, Texture } from 'playcanvas';
import { expect, it, vi } from 'vitest';
import { createLandmarkEarthquake } from '../src/playground/landmarkEarthquake';
import { createLandmarkQuakeSim } from '../src/playground/landmarkQuakeSim';
import {
  chunksFromCells, chunksFromIds, createQuakeSortUpdater, invertAffine, nextSortInterval, transformPoint,
} from '../src/playground/quakeSortCenters';
import type { ChunkPoseSim } from '../src/playground/quakeTexture';

const rotX = new Mat4().setFromEulerAngles(-90, 0, 0);
const model = new Mat4().mul2(new Mat4().setTranslate(0.3, -0.2, 0.5), rotX).data;

function rng(seed: number) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32); }

it('inverts an affine model matrix', () => {
  const inv = invertAffine(model);
  const p = [0, 0, 0], q = [0, 0, 0];
  transformPoint(model, 1.5, -2, 0.25, p);
  transformPoint(inv, p[0], p[1], p[2], q);
  expect(q[0]).toBeCloseTo(1.5, 9); expect(q[1]).toBeCloseTo(-2, 9); expect(q[2]).toBeCloseTo(0.25, 9);
});

it('moves sort centers exactly like the quake shader (base + pose + R(local - pivot)), in model space', () => {
  const r = rng(7), n = 500, base = [0.1, 0.2, -0.3];
  const rest = Float32Array.from({ length: 3 * n }, () => 4 * r() - 2);
  const ids = Uint16Array.from({ length: n }, () => Math.floor(r() * 4));
  const chunks = [0, 1, 2, 3].map((index) => ({ id: `b${index}`, index, pivot: [r(), r(), r()] as [number, number, number], halfExtents: [1, 1, 1] as [number, number, number] }));
  const quat = new Quat().setFromEulerAngles(20, -35, 50).normalize();
  const poses = chunks.map((c, k) => ({ id: c.id, position: [c.pivot[0] + 0.3 * k, c.pivot[1] - 0.1, c.pivot[2] - 0.2 * k] as [number, number, number],
    rotation: (k === 0 ? [0, 0, 0, 1] : [quat.x, quat.y, quat.z, quat.w]) as [number, number, number, number] }));
  const sim = { layout: { chunks }, poses: () => poses, stress: new Float32Array(4) } as unknown as ChunkPoseSim;
  const updater = createQuakeSortUpdater(rest, chunksFromIds(ids, n, 4), model, base, 1e-6);
  const out = new Float32Array(3 * n);
  expect(updater.update(sim, out)).toBe(true);
  const inv = invertAffine(model), w = [0, 0, 0], m = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const c = chunks[ids[i]], pose = poses[ids[i]];
    transformPoint(model, rest[3 * i], rest[3 * i + 1], rest[3 * i + 2], w);
    const off = new Vec3(w[0] - base[0] - c.pivot[0], w[1] - base[1] - c.pivot[1], w[2] - base[2] - c.pivot[2]);
    new Quat(...pose.rotation).transformVector(off, off);
    transformPoint(inv, base[0] + pose.position[0] + off.x, base[1] + pose.position[1] + off.y, base[2] + pose.position[2] + off.z, m);
    for (let k = 0; k < 3; k++) expect(out[3 * i + k]).toBeCloseTo(m[k], 4);
  }
  // Nothing moved since the last write: no new sort.
  expect(updater.update(sim, out)).toBe(false);
  poses[2].position[0] += 0.01;
  expect(updater.update(sim, out)).toBe(true);
});

it('maps grid cells to chunks like quakeCell/quakeChunkId, with ground splats on chunk 0', () => {
  const identity = new Mat4().data;
  const cells = { x: 2, y: 1, z: 2 };
  const cellToChunk = Uint16Array.from([1, 2, 3, 4]); // index (z * y + y) * x + x
  const rest = Float32Array.from([-0.5, 0, 0.25, 0.5, 0, 0.25, -0.5, 0, 0.75, 0.5, 0, 0.75, 0.5, 0, -0.1, 9, 0, 9]);
  const { chunkOf } = chunksFromCells(rest, identity, [0, 0, 0], 1, [1, 1], cells, cellToChunk, 5);
  expect(Array.from(chunkOf)).toEqual([1, 2, 3, 4, 0, 4]);
  expect(Array.from(chunksFromIds(Uint16Array.from([1, 9]), 3, 5).chunkOf)).toEqual([1, 0, 0]);
});

it('throttles to at most 15 Hz, about 1/8 of the main thread, and slower for huge splat counts', () => {
  expect(nextSortInterval(0.5, 100_000)).toBeCloseTo(1000 / 15, 6);
  expect(nextSortInterval(20, 100_000)).toBe(160);
  expect(nextSortInterval(1, 2_000_000)).toBe(100);
});

it('feeds the moved centers to the engine during a quake and restores the rest centers on reset', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.08, halfDepth: 0.08, height: 1, strength: 3.5 });
  const r = rng(3), n = 4000;
  const rest = Float32Array.from({ length: 3 * n }, (_, i) => (i % 3 === 2 ? r() : 0.16 * r() - 0.08));
  const resource = { centers: rest as Float32Array | null, centersVersion: 0 };
  const pixels = new Float32Array(4 * 3 * 80);
  const poseTexture = { width: 80, lock: () => pixels, unlock: () => {} } as unknown as Texture;
  const splats = { customAabb: null as BoundingBox | null, setParameter: vi.fn(), setWorkBufferModifier: vi.fn() };
  const bounds = new BoundingBox(new Vec3(0, 0, 0.5), new Vec3(0.08, 0.08, 0.5));
  const node = { getWorldTransform: () => new Mat4() };
  const quake = createLandmarkEarthquake(splats as unknown as GSplatComponent, bounds, 0, { base: [0, 0, 0], halfWidth: 0.08, halfDepth: 0.08, bounceHeight: .4 }, {
    physics: sim, poseTexture, sortCenters: { resource, node },
  });
  quake.start();
  let t = 0;
  vi.spyOn(performance, 'now').mockImplementation(() => t * 1000);
  for (; t < 6; t += 1 / 60) quake.update(t);
  vi.restoreAllMocks();
  expect(quake.sortStats.updates).toBeGreaterThan(5);
  expect(quake.sortStats.updates).toBeLessThanOrEqual(6 * 15 + 1);
  expect(resource.centers).not.toBe(rest);
  expect(resource.centersVersion).toBeGreaterThan(5);
  const moved = resource.centers!;
  let maxShift = 0;
  for (let i = 0; i < moved.length; i++) maxShift = Math.max(maxShift, Math.abs(moved[i] - rest[i]));
  expect(maxShift).toBeGreaterThan(0.01);
  expect(moved.every(Number.isFinite)).toBe(true);
  const version = resource.centersVersion;
  quake.reset();
  expect(resource.centers).toBe(rest);
  expect(resource.centersVersion).toBe(version + 1);
  sim.dispose();
}, 60_000);

it('time-slices large re-sorts across frames and publishes each finished array once', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.08, halfDepth: 0.08, height: 1, strength: 3.5 });
  const r = rng(5), n = 200_000;
  const rest = Float32Array.from({ length: 3 * n }, (_, i) => (i % 3 === 2 ? r() : 0.16 * r() - 0.08));
  const resource = { centers: rest as Float32Array | null, centersVersion: 0 };
  const pixels = new Float32Array(4 * 3 * 80);
  const poseTexture = { width: 80, lock: () => pixels, unlock: () => {} } as unknown as Texture;
  const splats = { customAabb: null, setParameter: vi.fn(), setWorkBufferModifier: vi.fn() };
  const bounds = new BoundingBox(new Vec3(0, 0, 0.5), new Vec3(0.08, 0.08, 0.5));
  const quake = createLandmarkEarthquake(splats as unknown as GSplatComponent, bounds, 0, { base: [0, 0, 0], halfWidth: 0.08, halfDepth: 0.08, bounceHeight: .4 }, {
    physics: sim, poseTexture, sortCenters: { resource, node: { getWorldTransform: () => new Mat4() } },
  });
  quake.start();
  // Every clock read advances 2 ms, so each frame's fill stops after two 16k-splat steps.
  let clock = 0;
  vi.spyOn(performance, 'now').mockImplementation(() => (clock += 2));
  const versions: number[] = [];
  for (let frame = 1; frame <= 40; frame++) { quake.update(frame / 60); versions.push(resource.centersVersion); }
  vi.restoreAllMocks();
  const firstPublish = versions.findIndex((v) => v > 0);
  expect(firstPublish).toBeGreaterThanOrEqual(Math.ceil(n / 16_384 / 2) - 1);
  expect(versions[firstPublish]).toBe(1);
  for (let i = 1; i < versions.length; i++) expect(versions[i] - versions[i - 1]).toBeLessThanOrEqual(1);
  sim.dispose();
}, 60_000);

it('sort worker handler transforms with the shared fill and reuses recycled buffers', async () => {
  const { createQuakeSortHandler } = await import('../src/playground/quakeSortWorker');
  const results: { id: number; centers: Float32Array; minMax: Float64Array }[] = [];
  const handle = createQuakeSortHandler((result) => results.push(result));
  const rest = Float32Array.from([1, 2, 3, -1, 0, 4]);
  handle({ kind: 'init', rest, chunkOf: Uint16Array.from([0, 1]) });
  const affine = new Float64Array(24);
  affine.set([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 0); // identity
  affine.set([0, -1, 0, 1, 0, 0, 0, 0, 1, 10, 0, 0], 12); // 90° about z, then +10 x
  handle({ kind: 'job', id: 1, affine });
  expect(Array.from(results[0].centers)).toEqual([1, 2, 3, 10, -1, 4]);
  expect(Array.from(results[0].minMax)).toEqual([1, -1, 3, 10, 2, 4]);
  const buffer = results[0].centers.buffer as ArrayBuffer;
  handle({ kind: 'recycle', buffer });
  handle({ kind: 'job', id: 2, affine });
  expect(results[1].centers.buffer).toBe(buffer);
});
