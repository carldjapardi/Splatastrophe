import { expect, it } from 'vitest';
import json from '../public/models/sather-tower-parts.json';
import { CoastalRunup, coastalArrivalLead, coastalArrivalTime, coastalDuration, coastalScale } from '../src/playground/coastalRunup';
import { attachFlood, floodFroude, type FloodTarget } from '../src/playground/floodPhysics';
import { createStructuralQuakeSim, type StructuralLayoutJson } from '../src/playground/structuralQuakeSim';

it('uses the measured structural length scale instead of making every building 45 m wide', () => {
  const span = .065388;
  const scale = coastalScale(span, span, json.metersPerUnit);
  expect(scale * json.metersPerUnit).toBeCloseTo(1, 12);
  expect(scale / coastalScale(span, span)).toBeGreaterThan(3);
  expect(coastalScale(span, span, NaN)).toBe(coastalScale(span, span));
});

it('converts a local column to the foundation datum without flooding dry elevated land', () => {
  const model = new CoastalRunup(4, 1);
  model.water.depth.fill(0);
  model.water.discharge.fill(0);
  expect(model.field(40)).toEqual({depth: 0, velocity: 0});
  const at = (270 + 20) / model.water.dx;
  model.water.depth[at] = 2;
  model.water.discharge[at] = 6;
  expect(model.field(20).depth).toBeCloseTo(2 + model.water.bed[at] - model.water.bed[135], 10);
  expect(model.field(20).velocity).toBe(3);
});

it('starts every surge dry, a few seconds before the water reaches the base', () => {
  for (const amplitude of [.65, 1.3, 4, 7]) {
    const model = new CoastalRunup(amplitude, 1);
    expect(model.sample().depth).toBe(0);
    expect(coastalArrivalTime(amplitude) - model.start).toBeCloseTo(coastalArrivalLead, 10);
    model.advance(coastalArrivalLead + .4);
    expect(model.sample().depth).toBeGreaterThan(0);
  }
});

it('finishes at the exact end time and ignores invalid or backwards steps', () => {
  const model = new CoastalRunup(4, .01);
  model.advance(NaN);
  model.advance(-10);
  expect(model.time).toBeCloseTo(model.start, 10);
  model.advance(500);
  expect(model.time).toBe(coastalDuration);
  expect(model.sample().receding).toBe(true);
  const depth = model.sample().depth;
  model.advance(1);
  expect(model.sample().depth).toBe(depth);
});

it('loads Sather at the same water time under normal and heavily capped rendering', async () => {
  const results = [];
  for (const maxSubsteps of [8, 2]) {
    const [lo, hi] = json.meansAabb;
    const base: [number, number, number] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]];
    const sim = await createStructuralQuakeSim(json as unknown as StructuralLayoutJson, {base, strength: 0});
    const scale = 1 / json.metersPerUnit;
    const model = new CoastalRunup(7, scale);
    const froude = floodFroude(sim.gravity, scale);
    sim.setDrive('still');
    let solvedSeconds = 0, peakWet = 0;
    const flood = attachFlood(sim as unknown as FloodTarget, {scale, froude, field: y => model.field(y),
      advanceWater(seconds) { solvedSeconds += seconds; model.advance(seconds); }});
    try {
      for (let frame = 0; frame < 4000 && model.time < 30 - 1e-7; frame++) {
        sim.advanceTo(sim.time + 1 / 15, {maxSubsteps, timeBudgetMs: Infinity});
        peakWet = Math.max(peakWet, flood.wetBodies);
        expect(model.time).toBeCloseTo(model.start + solvedSeconds, 8);
      }
      expect(model.time).toBeCloseTo(30, 7);
      expect(peakWet).toBeGreaterThan(0);
      expect(flood.peakDrag).toBeGreaterThan(0);
      expect(sim.groundDisplacement).toEqual([0, 0]);
      expect(sim.poses().every(p => [...p.position, ...p.rotation].every(Number.isFinite))).toBe(true);
      results.push({depth: model.sample().depth, peakDrag: flood.peakDrag, wet: peakWet, broken: flood.broken});
      flood.dispose();
      const stoppedAt = model.time;
      sim.advanceTo(sim.time + .1);
      expect(model.time).toBe(stoppedAt);
    } finally {
      flood.dispose();
      sim.dispose();
    }
  }
  expect(results[0].depth).toBeCloseTo(results[1].depth, 9);
  expect(results[0].peakDrag).toBeCloseTo(results[1].peakDrag, 9);
  expect(results[0].wet).toBe(results[1].wet);
  expect(results[0].broken).toBe(results[1].broken);
}, 60_000);
