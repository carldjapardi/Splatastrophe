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
import { bondLaw } from '../src/playground/bondedTowerSim';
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
    // Sather Tower v2 follows the construction member by member (~500 bodies); the Gate stays coarse.
    if (name === 'sather-tower') { expect(json.parts.length).toBeGreaterThanOrEqual(300); expect(json.parts.length).toBeLessThanOrEqual(1000); }
    else expect(json.parts.length + 1).toBeLessThanOrEqual(80);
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

const standingCount = (sim: { isStanding?: (id: string) => boolean }, json: Layout) => json.parts.filter((part) => sim.isStanding!(part.id)).length;

it('Sather Tower: gravity alone breaks nothing (pre-settled bonds)', async () => {
  const json = load('sather-tower');
  const sim = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 0 });
  for (let f = 1; f <= 4 * 60; f++) sim.advanceTo(f / 60);
  expect(sim.events.length).toBe(0);
  expect(standingCount(sim as never, json)).toBe(json.parts.length);
  sim.dispose();
}, 60_000);

it('Sather Tower: M6.5 stands with minor mortar cracks; M8 cracks more, into the belfry, and still stands', async () => {
  const json = load('sather-tower');
  const m65 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 1 });
  for (let f = 1; f <= 8 * 60; f++) m65.advanceTo(f / 60);
  expect(standingCount(m65 as never, json)).toBe(json.parts.length);
  expect(m65.events.length).toBeGreaterThan(0);
  expect(m65.events.length).toBeLessThan(0.05 * json.joints.length);
  expect(m65.events.every((event) => event.mode.startsWith('bed opens'))).toBe(true);
  expect(dropOf(m65, 'finial')).toBeLessThan(0.01);
  const cracks65 = m65.events.length;
  m65.dispose();
  const m8 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: 0.266498 / 0.155023 });
  for (let f = 1; f <= 8 * 60; f++) m8.advanceTo(f / 60);
  expect(m8.events.length).toBeGreaterThan(cracks65);
  expect(m8.events.some((event) => event.joint.includes('belfry'))).toBe(true);
  expect(m8.events.some((event) => /fractures/.test(event.mode))).toBe(false);
  expect(standingCount(m8 as never, json)).toBe(json.parts.length);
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
  expect(structural.map((entry) => entry.id).sort()).toEqual([
    'brandenburg-gate', 'montreal-clock-tower', 'sather-tower', 'westmount-city-hall',
  ]);
  for (const entry of structural) {
    if (entry.fixture !== 'static-sog') continue;
    if (entry.id === 'montreal-clock-tower' || entry.id === 'westmount-city-hall') {
      expect(entry.asset).toMatch(new RegExp(`^models/${entry.id}-structure-[0-9a-f]{12}\\.sog$`));
      const stem = entry.asset.slice(0, -'.sog'.length);
      expect(entry.physics).toEqual({ kind: 'structural-parts', layout: `${stem}.json`, splatIds: `${stem}.bin` });
      continue;
    }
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

  it('Sather Tower: Mw 9 yields steel but stands; Mw 10 fails from the top (belfry piers, crown, spire) and leaves the shaft frame', async () => {
    const json = load('sather-tower');
    const m9 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: strengthAt(9) });
    play(m9, 12);
    expect(m9.events.some((event) => event.mode === 'steel yields')).toBe(true);
    for (const id of ['belfry-pier-ne', 'crown-truss', 'finial', 's6-col-e1']) expect(dropOf(m9, id)).toBeLessThan(0.05);
    m9.dispose();
    const m10 = await createStructuralQuakeSim(json, { base: baseOf(json), strength: strengthAt(10) });
    play(m10, 12);
    const fractures = m10.events.filter((event) => /fractures/.test(event.mode));
    expect(fractures[0].joint).toContain('belfry-pier');
    for (const id of ['spire-2-e', 'finial', 'lantern']) expect(dropOf(m10, id)).toBeGreaterThan(0.5);
    for (const id of ['belfry-pier-ne', 'belfry-pier-sw', 'crown-truss']) expect((m10 as { isStanding?: (id: string) => boolean }).isStanding!(id)).toBe(false);
    for (const id of ['s1-col-e1', 's6-col-e1']) expect(dropOf(m10, id)).toBeLessThan(0.05);
    expect(json.parts.filter((part) => dropOf(m10, part.id) > 0.05).length).toBeGreaterThanOrEqual(60);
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

describe('bonded-tower bond laws (DEM)', () => {
  const mortar = { eps_t: 2.5e-4, eps_s: 5e-4, mu: 0.7 };
  const steel = { eps_y: 3.07e-4, eps_u: 0.015 };
  it('mortar opens in tension at 2.5e-4 and slides at 5e-4 + 0.7 x compression; weak courses at 0.35x', () => {
    expect(bondLaw.mortarFails(2.4e-4, 0, 0, mortar)).toBeNull();
    expect(bondLaw.mortarFails(2.5e-4, 0, 0, mortar)).toBe('bed opens (tension)');
    expect(bondLaw.mortarFails(0.9e-4, 0, 0, mortar, 0.35)).toBe('bed opens (tension)');
    expect(bondLaw.mortarFails(0, 5.5e-4, 1e-4, mortar)).toBeNull();
    expect(bondLaw.mortarFails(0, 5.8e-4, 1e-4, mortar)).toBe('bed slides (Mohr-Coulomb)');
  });
  it('steel is elastic-perfectly-plastic and fractures after 1.5% accumulated plastic strain (0.525% weak)', () => {
    const e = bondLaw.steel(2e-4, 0, 0, steel);
    expect(e.plastic).toBe(0); expect(e.stress).toBeCloseTo(2e-4, 12);
    const y = bondLaw.steel(1e-3, 0, 0, steel);
    expect(y.stress).toBeCloseTo(3.07e-4, 12); expect(y.accumulated).toBeCloseTo(1e-3 - 3.07e-4, 12); expect(y.fractured).toBe(false);
    let p = 0, acc = 0, broke = -1;
    for (let cycle = 0; cycle < 40 && broke < 0; cycle++) {
      for (const strain of [4e-3, -4e-3]) { const r = bondLaw.steel(strain, p, acc, steel); p = r.plastic; acc = r.accumulated; if (r.fractured) { broke = cycle; break; } }
    }
    expect(acc).toBeGreaterThanOrEqual(0.015);
    expect(bondLaw.steel(0.006, 0, 0, steel, 0.35).fractured).toBe(true);
    expect(bondLaw.steel(0.006, 0, 0, steel, 1).fractured).toBe(false);
  });
});

it('Sather Tower: the app path (no strength option, start() after the slider) shakes at the slider magnitude', async () => {
  const json = load('sather-tower');
  const sim = await createStructuralQuakeSim(json, { base: baseOf(json) });
  setMagnitude(10);
  try {
    sim.start();
    for (let f = 1; f <= 6 * 60; f++) sim.advanceTo(f / 60, quakeFrameLimits);
    expect((sim as { isStanding?: (id: string) => boolean }).isStanding!('belfry-pier-ne')).toBe(false);
  } finally { setMagnitude(6.5); sim.dispose(); }
}, 60_000);

it('Sather Tower: at M10 a slow (10 fps) tab still brings the spire down (sim plays slow-mo, never skips time)', async () => {
  const json = load('sather-tower');
  const sim = await createStructuralQuakeSim(json, { base: baseOf(json) });
  setMagnitude(10);
  try {
    sim.start();
    for (let f = 1; f <= 200; f++) sim.advanceTo(f / 10, quakeFrameLimits);
    const z = sim.pose('spire-2-e').position[2] * json.metersPerUnit;
    expect(z).toBeLessThan(30);
  } finally { setMagnitude(6.5); sim.dispose(); }
}, 60_000);
