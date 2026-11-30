import { describe, expect, it } from 'vitest';
// @ts-expect-error vitest runs this file in Node
import { readFileSync } from 'node:fs';
// @ts-expect-error vitest runs this file in Node
import { execFileSync } from 'node:child_process';
// @ts-expect-error vitest runs this file in Node
import { fileURLToPath } from 'node:url';
import catalog from '../public/catalog.json';
import { parseCatalog } from '../src/playground/catalog';
import { earthquakeDuration } from '../src/playground/landmarkEarthquake';
import { currentMagnitude, ground, magnitudeExcess, maxMagnitude, scenarioPga, setMagnitude } from '../src/playground/quakeProxy';
import { quakeFrameLimits } from '../src/playground/landmarkQuakeSim';
import { createStructuralQuakeSim, leverShares, STATIC_CHUNK_ID, type StructuralLayoutJson } from '../src/playground/structuralQuakeSim';

type Layout = StructuralLayoutJson & { meansAabb: [number[], number[]] };
const script = fileURLToPath(new URL('../scripts/structural_parts.py', import.meta.url));
const load = (name: string) => JSON.parse(readFileSync(`public/models/${name}-parts.json`, 'utf8')) as Layout;
const baseOf = (json: Layout): [number, number, number] => {
  const [lo, hi] = json.meansAabb;
  return [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]];
};
const landmarks = ['sather-tower', 'brandenburg-gate'];

describe.each(landmarks)('%s structural layout', (name) => {
  const json = load(name);

  it('has named members with rationale, materials, and non-overlapping boxes', () => {
    expect(json.parts.length).toBeGreaterThan(30);
    expect(json.parts.length + 1).toBeLessThanOrEqual(80);
    const tol = 1e-4 * (json.metersPerUnit > 10 ? 1 : 50);
    for (const part of json.parts) {
      expect(part.rationale.length).toBeGreaterThan(30);
      expect(json.materials[part.material]).toBeDefined();
      expect(part.mass_kg).toBeGreaterThan(0);
    }
    for (const [i, a] of json.parts.entries()) for (const b of json.parts.slice(i + 1)) {
      const overlap = [0, 1, 2].map((k) => Math.min(a.max[k], b.max[k]) - Math.max(a.min[k], b.min[k]));
      expect(overlap.every((v) => v > tol), `${a.id} overlaps ${b.id}`).toBe(false);
    }
    const ids = new Set(json.parts.map((part) => part.id));
    for (const joint of json.joints) {
      expect(ids.has(joint.bodyA)).toBe(true);
      expect(joint.bodyB === '__ground__' || ids.has(joint.bodyB)).toBe(true);
      expect(joint.area).toBeGreaterThan(0);
    }
    expect(json.joints.some((joint) => joint.kind === 'ground')).toBe(true);
  });

  it('maps every packed SOG splat to a nearby body, in splat.index order', () => {
    const report = JSON.parse(execFileSync('python3', [script, '--report-only', name], { encoding: 'utf8', maxBuffer: 1 << 24 })) as {
      splatCount: number; idCount: number; partCount: number; matchesRecomputed: boolean; emptyParts: string[];
      maxDistanceM: number; p99DistanceM: number; fractionInside: number; fractionWithin05m: number; interiorSplats: number; staticSplats: number;
    };
    expect(report.idCount).toBe(report.splatCount);
    expect(report.matchesRecomputed).toBe(true);
    expect(report.emptyParts).toEqual([]);
    expect(report.interiorSplats).toBeGreaterThan(50_000);
    // Locality: a splat lies inside its body or within 1.5 m of it (ornament overhangs).
    expect(report.maxDistanceM).toBeLessThanOrEqual(1.5);
    expect(report.p99DistanceM).toBeLessThan(1.0);
    expect(report.fractionInside).toBeGreaterThan(0.8);
    expect(report.fractionWithin05m).toBeGreaterThan(0.97);
  }, 120_000);

  it('stands under gravity alone', async () => {
    const sim = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 0 });
    sim.advanceTo(6);
    expect(sim.events).toEqual([]);
    expect(sim.jointsIntact()).toBe(json.joints.length);
    const rest = new Map(sim.layout.chunks.map((chunk) => [chunk.id, chunk.pivot]));
    for (const pose of sim.poses()) {
      const r = rest.get(pose.id)!;
      expect(Math.hypot(...pose.position.map((v, i) => v - r[i]))).toBeLessThan(0.01 * sim.layout.height);
    }
    sim.dispose();
  }, 60_000);

  it('stays inside the frame budget and recovers from a stall', async () => {
    const sim = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 1 });
    const times: number[] = [];
    for (let t = 1 / 60; t <= 5; t += 1 / 60) {
      const start = performance.now();
      sim.advanceTo(t, quakeFrameLimits);
      times.push(performance.now() - start);
    }
    times.sort((a, b) => a - b);
    expect(times[Math.floor(0.95 * times.length)]).toBeLessThan(10);
    const start = performance.now();
    sim.advanceTo(6.0, quakeFrameLimits);
    expect(performance.now() - start).toBeLessThan(40);
    expect(sim.time).toBeCloseTo(6.0, 5);
    sim.dispose();
  }, 60_000);
});

const dropOf = (sim: Awaited<ReturnType<typeof createStructuralQuakeSim>>, id: string) => {
  const rest = sim.layout.chunks.find((chunk) => chunk.id === id)!.pivot;
  return (rest[2] - sim.pose(id).position[2]) / sim.layout.height;
};

it('Sather Tower: M6.5 yields the belfry and shaft without collapse; M8 drops the spire', async () => {
  const json = load('sather-tower');
  const m65 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 1 });
  m65.advanceTo(8);
  expect(m65.events.some((event) => event.mode === 'plastic hinge' && event.joint.includes('belfry-pier'))).toBe(true);
  expect(dropOf(m65, 'crown')).toBeLessThan(0.05);
  expect(dropOf(m65, 'core-6')).toBeLessThan(0.05);
  m65.dispose();
  const m8 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 0.266498 / 0.155023 });
  m8.advanceTo(8);
  expect(dropOf(m8, 'spire-upper')).toBeGreaterThan(0.3);
  expect(dropOf(m8, 'core-6')).toBeLessThan(0.05);
  m8.dispose();
}, 60_000);

it('Brandenburg Gate: M6.5 topples slender portico columns while the main portal rocks but stands', async () => {
  const json = load('brandenburg-gate');
  const sim = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 1 });
  sim.advanceTo(8);
  const fallen = json.parts.filter((part) => dropOf(sim, part.id) > 0.05).map((part) => part.id);
  expect(fallen.filter((id) => id.startsWith('portico')).length).toBeGreaterThanOrEqual(5);
  for (const id of ['lintel-3', 'attic-center', 'quadriga']) expect(dropOf(sim, id)).toBeLessThan(0.05);
  expect(sim.events.some((event) => event.mode.startsWith('bed'))).toBe(true);
  sim.dispose();
}, 60_000);

it('keeps the static ground chunk first and moving with the ground', async () => {
  const json = load('sather-tower');
  const sim = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 1 });
  expect(sim.layout.chunks[0].id).toBe(STATIC_CHUNK_ID);
  sim.advanceTo(1.2);
  const [gx, gy] = sim.groundDisplacement;
  expect(sim.poses()[0].position[0]).toBeCloseTo(gx, 9);
  expect(sim.poses()[0].position[1]).toBeCloseTo(gy, 9);
  sim.dispose();
});

it('registers the structural-parts assets in the catalog', () => {
  const entries = parseCatalog(catalog);
  const structural = entries.filter((entry) => entry.fixture === 'static-sog' && entry.physics?.kind === 'structural-parts');
  expect(structural.map((entry) => entry.id).sort()).toEqual(['brandenburg-gate', 'sather-tower']);
  for (const entry of structural) {
    if (entry.fixture !== 'static-sog') continue;
    expect(entry.asset).toMatch(new RegExp(`^models/${entry.id}-parts-surface-[0-9a-f]{12}\\.sog$`));
    expect(entry.physics).toEqual({ kind: 'structural-parts', layout: `models/${entry.id}-parts.json`, splatIds: `models/${entry.id}-part-ids.bin` });
  }
});

it('shares a load between supports by the lever rule, including collinear supports', () => {
  const f = leverShares([[0, 0], [10, 0]], [1, 1], 2.5, 0);
  expect(f[0]).toBeCloseTo(0.75, 6);
  expect(f[1]).toBeCloseTo(0.25, 6);
  const g = leverShares([[0, 0], [4, 0.001], [10, 0]], [5, 1, 1], 4, 3);
  expect(g.every((v) => v >= 0)).toBe(true);
  expect(g.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
  expect(leverShares([[0, 0], [10, 0]], [1, 1], 12, 0)).toEqual([0, 1]);
});

describe('Mw 9 and 10 stress tests', () => {
  it('extrapolates the magnitude scale above Mw 8 without changing the calibrated range', () => {
    try {
      setMagnitude(8);
      const m8 = scenarioPga();
      expect(m8).toBeCloseTo(0.266498, 6);
      expect(earthquakeDuration).toBeCloseTo(4.8, 9);
      setMagnitude(9);
      expect(scenarioPga() / m8).toBeCloseTo(1.435, 2);
      expect(earthquakeDuration).toBeCloseTo(3.4 * 1.6 + 1.4, 6);
      setMagnitude(12);
      expect(currentMagnitude()).toBe(maxMagnitude);
      expect(earthquakeDuration).toBeCloseTo(3.4 * 2.2 + 1.4, 6);
      expect(magnitudeExcess(1)).toBe(0);
      expect(ground(1.1, 1)).toEqual(ground(1.1, 1));
      // No long-period term at or below Mw 8.
      expect(ground(1.3, 1)[0]).toBeCloseTo(Math.sin(Math.PI * 1.3 / 3.4) ** 2 * (.005 * Math.sin(14 * 1.3) + .0015 * Math.sin(23 * 1.3)), 12);
    } finally { setMagnitude(6.5); }
  });

  // Step like the app (one call per 60 Hz frame): break checks run at every frame end, so
  // single-shot advanceTo(12) takes a slightly different (chaotic) path.
  const play = (sim: { advanceTo(t: number): void }, until: number) => { for (let f = 1; f <= until * 60; f++) sim.advanceTo(f / 60); };
  const strengthAt = (m: number) => { setMagnitude(m); const s = scenarioPga() / 0.155023; setMagnitude(6.5); return s; };

  it.each(landmarks)('%s stays finite, on the slab, and inside the frame budget at Mw 10', async (name) => {
    const json = load(name);
    const sim = await createStructuralQuakeSim(json, { base: baseOf(json), strength: strengthAt(10) });
    const times: number[] = [];
    for (let t = 1 / 60; t <= 12; t += 1 / 60) {
      const start = performance.now();
      sim.advanceTo(t, quakeFrameLimits);
      times.push(performance.now() - start);
    }
    times.sort((a, b) => a - b);
    expect(times[Math.floor(0.95 * times.length)]).toBeLessThan(10);
    const H = sim.layout.height;
    for (const pose of sim.poses()) {
      expect(pose.position.every(Number.isFinite)).toBe(true);
      expect(Math.hypot(pose.position[0], pose.position[1])).toBeLessThan(6 * H);
      expect(pose.position[2]).toBeGreaterThan(-1.01 * H);
    }
    sim.dispose();
  }, 60_000);

  it('Sather Tower: Mw 9 drops the belfry, crown and spire; Mw 10 brings down the upper shaft', async () => {
    const json = load('sather-tower');
    const m9 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: strengthAt(9) });
    play(m9, 12);
    for (const id of ['crown', 'spire-upper', 'belfry-pier-ne']) expect(dropOf(m9, id)).toBeGreaterThan(0.05);
    expect(dropOf(m9, 'core-3')).toBeLessThan(0.05);
    m9.dispose();
    const m10 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: strengthAt(10) });
    play(m10, 12);
    expect(dropOf(m10, 'core-5')).toBeGreaterThan(0.05);
    expect(json.parts.filter((part) => dropOf(m10, part.id) > 0.05).length).toBeGreaterThanOrEqual(20);
    m10.dispose();
  }, 60_000);

  it('Brandenburg Gate: Mw 9 and 10 drop the entablature and Quadriga and level most of it', async () => {
    const json = load('brandenburg-gate');
    const m9 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: strengthAt(9) });
    play(m9, 12);
    for (const id of ['lintel-3', 'attic-center', 'quadriga']) expect(dropOf(m9, id)).toBeGreaterThan(0.05);
    expect(json.parts.filter((part) => dropOf(m9, part.id) > 0.05).length).toBeGreaterThanOrEqual(45);
    m9.dispose();
    const m10 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: strengthAt(10) });
    play(m10, 12);
    expect(json.parts.filter((part) => dropOf(m10, part.id) > 0.05).length).toBeGreaterThanOrEqual(50);
    m10.dispose();
  }, 60_000);
});
