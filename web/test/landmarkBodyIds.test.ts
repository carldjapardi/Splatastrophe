import { BoundingBox, Vec3 } from 'playcanvas';
import type { GSplatComponent, Texture } from 'playcanvas';
import { expect, it, vi } from 'vitest';
// @ts-expect-error vitest runs this file in Node
import { readFileSync } from 'node:fs';
import { createLandmarkEarthquake, landmarkShaderDefines } from '../src/playground/landmarkEarthquake';
import { writeChunkPoses, type ChunkPoseSim } from '../src/playground/quakeTexture';
import { createStructuralQuakeSim, type StructuralLayoutJson } from '../src/playground/structuralQuakeSim';
import { setMagnitude, scenarioPga } from '../src/playground/quakeProxy';

const motion = { base: [0, 0, 0] as [number, number, number], halfWidth: 2, halfDepth: 1, bounceHeight: .4 };

function shaderFor(grainScatter: boolean | undefined) {
  const splats = { customAabb: null, setParameter: vi.fn(), setWorkBufferModifier: vi.fn() };
  const bounds = new BoundingBox(new Vec3(0, 0, 2), new Vec3(2, 2, 2));
  const earthquake = createLandmarkEarthquake(splats as unknown as GSplatComponent, bounds, 0, motion, {
    clumpIds: {} as Texture, grainScatter,
  });
  earthquake.start();
  return (splats.setWorkBufferModifier.mock.calls.at(-1)![0] as { glsl: string }).glsl;
}

it('gives structural landmarks per-splat body ids without the sand-grain effect', () => {
  for (const glsl of [shaderFor(false), shaderFor(undefined)]) {
    expect(glsl).toContain('#define SPLAT_BODY_IDS');
    expect(glsl).not.toContain('#define SAND_GRAINS');
  }
  const sand = shaderFor(true);
  expect(sand).toContain('#define SPLAT_BODY_IDS');
  expect(sand).toContain('#define SAND_GRAINS');
  expect(landmarkShaderDefines({ bodyIds: false })).not.toMatch(/SAND_GRAINS|SPLAT_BODY_IDS/);
  // The ballistic scatter and the 0.55 shrink only exist inside the sand-grain blocks.
  const shaderSource = readFileSync('src/playground/landmarkEarthquake.glsl', 'utf8') as string;
  for (const marker of ['scale *= 0.55', 'ballistic grain path']) {
    const at = shaderSource.indexOf(marker);
    expect(shaderSource.lastIndexOf('#ifdef SAND_GRAINS', at)).toBeGreaterThan(shaderSource.lastIndexOf('#endif', at));
  }
  expect(shaderSource).not.toContain('SAND_CASTLE_CLUMPS');
});

it('only the sand castle opts into grain scatter in the app', () => {
  const source = readFileSync('src/playground/landmark.ts', 'utf8') as string;
  expect(source).toMatch(/grainScatter:\s*sandCastle\b/);
});

function fakeTexture(width: number) {
  const pixels = new Float32Array(width * 3 * 4).fill(-1);
  return { texture: { width, lock: () => pixels, unlock: () => {} } as unknown as Texture, pixels };
}

it('structural parts never write a grain-release time, even after members break', async () => {
  const json = JSON.parse(readFileSync('public/models/sather-tower-parts.json', 'utf8')) as StructuralLayoutJson & { meansAabb: number[][] };
  setMagnitude(10);
  const strength = scenarioPga() / 0.155023;
  setMagnitude(6.5);
  const sim = await createStructuralQuakeSim(json, { base: [0, 0, json.meansAabb[0][2]], strength });
  for (let f = 1; f <= 6 * 60; f++) sim.advanceTo(f / 60);
  expect(Array.from(sim.release).some(Number.isFinite)).toBe(true);
  const { texture, pixels } = fakeTexture(sim.layout.chunks.length);
  writeChunkPoses(texture, sim);
  const width = sim.layout.chunks.length;
  for (let i = 0; i < width; i++) {
    expect(pixels[4 * (width + i) + 3]).toBe(0);
    for (let k = 0; k < 12; k++) expect(Number.isFinite(pixels[4 * ((k >> 2) * width + i) + (k & 3)])).toBe(true);
  }
  sim.dispose();
}, 60_000);

it('sanitizes non-finite release times and stress to 0', () => {
  const chunks = [0, 1, 2].map((index) => ({ id: `c${index}`, index, pivot: [index, 0, 0] as [number, number, number], halfExtents: [1, 1, 1] as [number, number, number] }));
  const sim = {
    layout: { chunks },
    poses: () => chunks.map((chunk) => ({ id: chunk.id, position: chunk.pivot, rotation: [0, 0, 0, 1] as [number, number, number, number] })),
    stress: new Float32Array([Infinity, NaN, 0.5]),
    releaseTime: new Float32Array([Infinity, 0, 2.5]),
  } as unknown as ChunkPoseSim;
  const { texture, pixels } = fakeTexture(3);
  writeChunkPoses(texture, sim);
  expect([pixels[3], pixels[7], pixels[11]]).toEqual([0, 0, 0.5]);
  expect([pixels[12 + 3], pixels[12 + 7], pixels[12 + 11]]).toEqual([0, 0, 2.5]);
});
