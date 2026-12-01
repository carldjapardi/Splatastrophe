import { describe, expect, it, vi } from 'vitest';
// @ts-expect-error vitest runs this file in Node
import { readFileSync } from 'node:fs';
import { BoundingBox, Vec3 } from 'playcanvas';
import type { GSplatComponent, Texture } from 'playcanvas';
import { attachFlood, dislodgeDemand, floodFroude, hydroLoad, rotatedHalfExtents, WATER_DENSITY, type FloodTarget, type HydroMaterial } from '../src/playground/floodPhysics';
import { sampleTransect } from '../src/playground/landmarkWater';
import { coastalWave } from '../src/playground/shallowWater';
import { createLandmarkQuakeSim, quakeFrameLimits, type QuakeStepLimits } from '../src/playground/landmarkQuakeSim';
import { createStructuralQuakeSim, type StructuralLayoutJson } from '../src/playground/structuralQuakeSim';
import { createSandCastleQuakeSim } from '../src/playground/sandCastleQuakeSim';
import { sandCastleLayout } from '../src/playground/sandCastlePhysics';
import { createLandmarkEarthquake } from '../src/playground/landmarkEarthquake';

const rock: HydroMaterial = { bodyDensity: 2000, friction: 0.6, cohesion: 0.2 };
const frame = { scale: 1, froude: 1 };
const box = (z: number, velocity = [0, 0, 0]) => ({ position: [0, 0, z], rotation: [0, 0, 0, 1], halfExtents: [1, 1, 1], velocity });

describe('hydroLoad', () => {
  it('is zero above the water and for still water gives only buoyancy', () => {
    expect(hydroLoad(box(5), { depth: 2, velocity: 4 }, frame, rock).wet).toBe(0);
    const still = hydroLoad(box(1), { depth: 3, velocity: 0 }, frame, rock);
    expect(still.wet).toBe(1);
    expect(still.drag.every((v) => Math.abs(v) < 1e-12)).toBe(true);
    expect(still.buoyancy).toBeCloseTo(WATER_DENSITY / 2000, 9);
  });

  it('drags along the flow with rho*Cd*A*|u|u over the wetted face', () => {
    const half = hydroLoad(box(1), { depth: 1, velocity: 3 }, frame, rock);
    expect(half.wet).toBeCloseTo(0.5, 9);
    expect(half.buoyancy).toBeCloseTo(0.5 * WATER_DENSITY / 2000, 9);
    expect(half.centerZ).toBeCloseTo(0.5, 9);
    // F = ½ ρ Cd (2 m × 1 m) u²; weight = ρb g (8 m³).
    expect(half.drag[1]).toBeCloseTo(0.5 * WATER_DENSITY * 1.2 * 2 * 9 / (2000 * 8 * 9.81), 9);
    const fast = hydroLoad(box(1), { depth: 1, velocity: 6 }, frame, rock);
    expect(fast.drag[1] / half.drag[1]).toBeCloseTo(4, 9);
    const back = hydroLoad(box(1), { depth: 1, velocity: -3 }, frame, rock);
    expect(back.drag[1]).toBeCloseTo(-half.drag[1], 12);
  });

  it('uses the velocity relative to the body, in model units', () => {
    // A body already moving with the water feels no drag; scale and Froude time convert scene speed.
    const scaled = { scale: 0.5, froude: 2 };
    const riding = hydroLoad({ ...box(0.5, [0, 3, 0]), halfExtents: [0.5, 0.5, 0.5] }, { depth: 2, velocity: 3 }, scaled, rock);
    expect(riding.drag[1]).toBeCloseTo(0, 12);
    const sinking = hydroLoad(box(1, [0, 0, -2]), { depth: 3, velocity: 0 }, frame, rock);
    expect(sinking.drag[2]).toBeGreaterThan(0);
  });

  it('accounts for rotation and rejects non-finite water', () => {
    const s = Math.SQRT1_2;
    expect(rotatedHalfExtents([s, 0, 0, s], [1, 2, 3]).map((v) => +v.toFixed(9))).toEqual([1, 3, 2]);
    expect(hydroLoad(box(1), { depth: Number.NaN, velocity: 1 }, frame, rock).wet).toBe(0);
    expect(hydroLoad(box(1), { depth: 1, velocity: Number.NaN }, frame, rock).drag.every(Number.isFinite)).toBe(true);
  });

  it('dislodges when drag beats friction on the buoyant weight plus cohesion', () => {
    const load = hydroLoad(box(1), { depth: 1, velocity: 3 }, frame, rock);
    const resist = rock.friction * (1 - load.buoyancy) + rock.cohesion;
    expect(dislodgeDemand(load, rock)).toBeCloseTo(load.drag[1] / resist, 9);
    expect(dislodgeDemand(load, rock)).toBeLessThan(1);
    expect(dislodgeDemand(hydroLoad(box(1), { depth: 2, velocity: 12 }, frame, rock), rock)).toBeGreaterThan(1);
  });
});

it('samples the shallow-water transect at landmark-relative positions', () => {
  const short = { depth: [0, 1, 2, 0], discharge: [0, 2, 8, 0], dx: 2 };
  // shoreStation (270 m) is off this short array: clamp and stay finite.
  expect(Number.isFinite(sampleTransect(short, 1, 0).depth)).toBe(true);
  const wave = coastalWave(4);
  wave.advance(25);
  const here = sampleTransect(wave, 1, 0);
  expect(here.depth).toBeGreaterThan(0.5);
  expect(here.velocity).toBeGreaterThan(1);
  const i = 270 / wave.dx;
  expect(sampleTransect(wave, 1, 1).depth).toBeCloseTo(0.5 * (wave.depth[i] + wave.depth[i + 1]), 9);
  expect(sampleTransect(wave, 1, 1e6).velocity).toBe(0);
});

type FloodSim = FloodTarget & {
  start(strength?: number): void;
  advanceTo(t: number, limits?: QuakeStepLimits): void;
  poses(): { id: string; position: number[] }[];
  lastSubsteps?: number;
  setDrive?(drive: 'quake' | 'still'): void;
};

/** Run a flood the way landmarkHazards does: water at 8×, physics on the Froude clock, frame caps. */
async function runFlood(sim: FloodSim, halfSpan: number, amplitude: number, waterSeconds: number) {
  const scale = 2 * halfSpan / 45;
  const water = coastalWave(amplitude);
  water.advance(18);
  // As landmarkEarthquake.startStill(): no ground motion, gravity and the flow only.
  sim.start(0);
  sim.setDrive?.('still');
  const rest = new Map(sim.poses().map((pose) => [pose.id, [...pose.position]]));
  const froude = floodFroude(sim.gravity, scale);
  const flood = attachFlood(sim, { field: (y) => sampleTransect(water, scale, y), scale, froude });
  let clock = 0, maxSubsteps = 0;
  for (let t = 0; t < waterSeconds; t += 8 / 60) {
    water.advance(8 / 60);
    clock += (8 / 60) / froude;
    sim.advanceTo(clock, { maxSubsteps: quakeFrameLimits.maxSubsteps, timeBudgetMs: Infinity });
    maxSubsteps = Math.max(maxSubsteps, sim.lastSubsteps ?? 0);
  }
  const poses = sim.poses();
  const shift = poses.map((pose) => {
    const r = rest.get(pose.id)!;
    return { id: pose.id, dy: pose.position[1] - r[1], d: Math.hypot(...pose.position.map((v, k) => v - r[k])), z: pose.position[2], z0: r[2] };
  });
  const result = { broken: flood.broken, shift, finite: poses.every((pose) => pose.position.every(Number.isFinite)), maxSubsteps };
  flood.dispose();
  return result;
}

it('breaks a grid landmark in a deep fast flow, carries pieces inland, and lets them settle', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.2, halfDepth: 0.2, height: 0.5 });
  sim.start(0);
  sim.setDrive('still');
  const scale = 0.01, froude = floodFroude(sim.gravity, scale);
  // Synthetic flow: 20 model metres deep (bottom ~40% of the building) at 20 m/s.
  const flood = attachFlood(sim, { field: () => ({ depth: 20, velocity: 20 }), scale, froude });
  const rest = new Map(sim.poses().map((pose) => [pose.id, [...pose.position]]));
  let t = 0;
  for (; t < 3; t += 1 / 60) sim.advanceTo(t, quakeFrameLimits);
  expect(flood.broken).toBeGreaterThan(0);
  const carried = sim.poses().filter((pose) => pose.position[1] - rest.get(pose.id)![1] > 0.05);
  expect(carried.length).toBeGreaterThan(3);
  // Water gone: gravity settles the debris on the ground.
  flood.dispose();
  for (const end = t + 12; t < end; t += 1 / 60) sim.advanceTo(t, quakeFrameLimits);
  const speeds = sim.bodyIds.map((id) => Math.hypot(...sim.assembly.bodyVelocity(id)));
  expect(Math.max(...speeds)).toBeLessThan(0.02 * Math.sqrt(sim.gravity * 0.5));
  expect(sim.poses().every((pose) => pose.position.every(Number.isFinite) && pose.position[2] > -0.01)).toBe(true);
  sim.start();
  sim.dispose();
}, 120_000);

it('leaves a grid landmark standing in the transect flow, which reaches only its base', async () => {
  const sim = await createLandmarkQuakeSim({ halfWidth: 0.2, halfDepth: 0.2, height: 0.5 });
  const run = await runFlood(sim, 0.2, 7, 40);
  expect(run.broken).toBe(0);
  expect(Math.max(...run.shift.map((s) => s.d))).toBeLessThan(0.002);
  expect(run.maxSubsteps).toBeLessThanOrEqual(quakeFrameLimits.maxSubsteps);
  sim.dispose();
}, 120_000);

const loadParts = (name: string) => JSON.parse(readFileSync(`public/models/${name}-parts.json`, 'utf8')) as StructuralLayoutJson & { meansAabb: [number[], number[]] };
async function structural(name: string) {
  const json = loadParts(name);
  const [lo, hi] = json.meansAabb;
  const sim = await createStructuralQuakeSim(json, { base: [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]] });
  return { sim, halfSpan: 0.5 * Math.max(hi[0] - lo[0], hi[1] - lo[1]) };
}

it('Brandenburg Gate: an extreme surge sweeps the portico columns off their beds; the gate stands', async () => {
  const { sim, halfSpan } = await structural('brandenburg-gate');
  const run = await runFlood(sim, halfSpan, 7, 30);
  expect(run.finite).toBe(true);
  const swept = sim.events.filter((event) => event.joint.includes('portico-'));
  expect(swept.length).toBeGreaterThan(10);
  // The gate's own columns, attic, and Quadriga stay bonded: base drag cannot overturn them.
  expect(sim.events.some((event) => /(^|\|)(col-|wall-|attic|quadriga|lintel)/.test(event.joint))).toBe(false);
  expect(run.maxSubsteps).toBeLessThanOrEqual(quakeFrameLimits.maxSubsteps);
  sim.start();
  sim.dispose();
}, 120_000);

it('Sather Tower: the transect flow reaches only the plinth and the tower stays bonded', async () => {
  const { sim, halfSpan } = await structural('sather-tower');
  const run = await runFlood(sim, halfSpan, 7, 40);
  expect(run.broken).toBe(0);
  expect(run.finite).toBe(true);
  sim.dispose();
}, 120_000);

it('sand castle: a moderate surge undermines the base, carries clumps inland, and the rest falls', async () => {
  const sim = await createSandCastleQuakeSim();
  const a = sandCastleLayout.aabb;
  const run = await runFlood(sim, 0.5 * Math.max(a.max[0] - a.min[0], a.max[1] - a.min[1]), 1.3, 16);
  expect(run.finite).toBe(true);
  expect(run.broken).toBeGreaterThan(50);
  expect(run.shift.filter((s) => s.dy > 0.5).length).toBeGreaterThan(20);
  // Clumps from well above the water line came down once the base was undermined.
  expect(run.shift.filter((s) => s.z0 > 2 && s.z < s.z0 - 0.5).length).toBeGreaterThan(5);
  expect(sim.releaseTime.some((time) => time > 0)).toBe(true);
  sim.start();
  sim.dispose();
}, 300_000);

it('startStill runs the physics pose shader with no ground motion and restores it on reset', () => {
  const splats = { customAabb: null, setParameter: vi.fn(), setWorkBufferModifier: vi.fn() };
  const texture = { width: 2, lock: () => new Float32Array(2 * 3 * 4), unlock: vi.fn() } as unknown as Texture;
  const physics = {
    layout: { chunks: [{ id: 'a', index: 0, pivot: [0, 0, 0.5] as [number, number, number] }] },
    stress: new Float32Array(1), firstBreak: Infinity,
    start: vi.fn(), advanceTo: vi.fn(),
    poses: () => [{ id: 'a', position: [0, 0, 0.5] as [number, number, number], rotation: [0, 0, 0, 1] as [number, number, number, number] }],
  };
  const quake = createLandmarkEarthquake(splats as unknown as GSplatComponent, new BoundingBox(new Vec3(0, 0, 0.5), new Vec3(1, 1, 0.5)), 0,
    { base: [0, 0, 0], halfWidth: 1, halfDepth: 1, bounceHeight: 0.3 }, { physics: physics as never, poseTexture: texture });
  quake.startStill();
  expect(physics.start).toHaveBeenLastCalledWith(0);
  expect(splats.setWorkBufferModifier).toHaveBeenLastCalledWith({ glsl: expect.stringContaining('#define RAPIER_CHUNKS') });
  quake.update(3);
  expect(physics.advanceTo).toHaveBeenLastCalledWith(3, quakeFrameLimits);
  const frames = splats.setParameter.mock.calls.filter(([name]) => name === 'uQuakeFrame');
  expect([...frames.at(-1)![1] as Float32Array]).toEqual([0, 0, 0, 0]);
  quake.reset();
  expect(physics.start).toHaveBeenLastCalledWith();
  expect(splats.setWorkBufferModifier).toHaveBeenLastCalledWith(null);
});
