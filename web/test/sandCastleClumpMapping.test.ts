import { expect, it } from 'vitest';
import { sandCastleLayout } from '../src/playground/sandCastlePhysics';

// @ts-expect-error vitest runs this file in Node
import { execFileSync } from 'node:child_process';
// @ts-expect-error vitest runs this file in Node
import { fileURLToPath } from 'node:url';

const remapScript = fileURLToPath(new URL('../scripts/remap_sand_castle_clump_ids.py', import.meta.url));

it('keeps each rigid clump much smaller than the castle in the layout frame', () => {
  const [hx, hy, hz] = sandCastleLayout.halfExtents;
  const min = sandCastleLayout.aabb.min;
  const max = sandCastleLayout.aabb.max;
  const spanX = max[0] - min[0] + 2 * hx;
  const spanY = max[1] - min[1] + 2 * hy;
  const spanZ = max[2] - min[2] + 2 * hz;
  const clumpSize = 2 * Math.max(hx, hy, hz);
  // Intended: 0.75 m clumps on a house-sized (~10 m) castle, not castle-sized bodies.
  expect(clumpSize).toBeLessThan(0.8);
  expect(spanZ).toBeGreaterThan(9);
  expect(Math.max(spanX, spanY)).toBeGreaterThan(10);
  expect(clumpSize / spanZ).toBeLessThan(0.12);
  expect(clumpSize / Math.max(spanX, spanY)).toBeLessThan(0.12);
});

it('maps every packed SOG splat to a clump whose center is about 1 m away', () => {
  const report = JSON.parse(execFileSync('python3', [remapScript, '--report-only'], {
    encoding: 'utf8',
  })) as {
    splatCount: number;
    clumpCount: number;
    clumpsUsed: number;
    emptyClumps: number;
    minSplatsPerClump: number;
    maxSplatsPerClump: number;
    medianDistance: number;
    p95Distance: number;
    maxDistance: number;
    fractionWithin1m: number;
    maxClumpSplatSpan: number;
    clumpSizeOverHeight: number;
    clumpSizeOverFootprint: number;
    sogSpan: number[];
  };

  expect(report.splatCount).toBe(353_632);
  expect(report.clumpCount).toBe(sandCastleLayout.count);
  expect(report.clumpsUsed).toBe(sandCastleLayout.count);
  expect(report.emptyClumps).toBe(0);
  expect(report.minSplatsPerClump).toBeGreaterThan(0);
  // No clump should own a castle-sized share of the volume.
  expect(report.maxSplatsPerClump).toBeLessThan(report.splatCount / 50);

  // Same world frame as the renderer: decoded SOG means are ~10 m tall, ~12 m across.
  expect(report.sogSpan[2]).toBeGreaterThan(9);
  expect(report.sogSpan[2]).toBeLessThan(12);
  expect(Math.max(report.sogSpan[0], report.sogSpan[1])).toBeGreaterThan(10);
  expect(report.clumpSizeOverHeight).toBeLessThan(0.12);
  expect(report.clumpSizeOverFootprint).toBeLessThan(0.12);

  // Ids must follow packed SOG order. The pre-pack PLY map looked like each
  // clump had gathered random blobs from across the whole castle (max ~12 m).
  expect(report.medianDistance).toBeLessThan(0.5);
  expect(report.p95Distance).toBeLessThan(1);
  expect(report.fractionWithin1m).toBeGreaterThan(0.99);
  expect(report.maxDistance).toBeLessThan(1.5);
  expect(report.maxClumpSplatSpan).toBeLessThan(2);
}, 30_000);
