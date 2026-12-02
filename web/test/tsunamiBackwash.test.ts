import {expect, it} from 'vitest';
import json from '../public/models/sather-tower-parts.json';
import {CoastalRunup} from '../src/playground/coastalRunup';
import {FloodExposure} from '../src/playground/floodExposure';
import {attachFlood, floodFroude, type FloodTarget} from '../src/playground/floodPhysics';
import {createStructuralQuakeSim, type StructuralLayoutJson} from '../src/playground/structuralQuakeSim';

it.each([7, 20])('returns the %s m surge seaward after its inland runup', amplitude => {
  const model = new CoastalRunup(amplitude, 1 / 92.4);
  let incoming = 0, outgoing = 0, outgoingDepth = 0;
  while (model.time < 150) {
    model.advance(.1);
    const column = model.field(0);
    incoming = Math.max(incoming, column.velocity);
    if (column.velocity < outgoing && column.depth > .2) {
      outgoing = column.velocity;
      outgoingDepth = column.depth;
    }
  }
  expect(incoming).toBeGreaterThan(2);
  expect(outgoing).toBeLessThan(-2);
  expect(outgoingDepth).toBeGreaterThan(.2);
});

it('shields inner members and reverses the exposed face with the return current', () => {
  const exposure = new FloodExposure();
  const surfaces = [-2, 0, 2].map(y => ({position: [0, y, 1], half: [1, .5, 1], wet: 1, velocity: 3}));
  expect(exposure.compute(surfaces)).toEqual([1, 0, 0]);
  expect(exposure.compute(surfaces.map(s => ({...s, velocity: -3})))).toEqual([0, 0, 1]);
});

async function surge(amplitude: number) {
  const [lo, hi] = json.meansAabb;
  const sim = await createStructuralQuakeSim(json as unknown as StructuralLayoutJson, {
    base: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]], strength: 0,
  });
  sim.setDrive('still');
  const scale = 1 / json.metersPerUnit;
  const model = new CoastalRunup(amplitude, scale);
  const flood = attachFlood(sim as unknown as FloodTarget, {scale, froude: floodFroude(sim.gravity, scale),
    field: y => model.field(y), advanceWater: dt => model.advance(dt), surfaceImpact: true});
  const start = new Map(sim.poses().map(p => [p.id, p.position[1]]));
  // Furthest any piece travels inland (metres), and how far the debris then comes back.
  const inland = () => Math.max(...sim.poses().map(p => (p.position[1] - start.get(p.id)!) * json.metersPerUnit));
  let peakInland = 0;
  try {
    for (let frame = 0; frame < 2400 && model.time < 145; frame++) {
      sim.advanceTo(sim.time + 1 / 15, {maxSubsteps: 8, timeBudgetMs: Infinity});
      peakInland = Math.max(peakInland, inland());
    }
    return {
      peakInland, endInland: inland(),
      broken: sim.events.filter(e => e.mode === 'flood: facing anchorage fails').map(e => e.joint),
      displaced: sim.events.filter(e => e.mode !== 'flood: facing anchorage fails'),
      finite: sim.poses().every(p => [...p.position, ...p.rotation].every(Number.isFinite)),
    };
  } finally {
    flood.dispose();
    sim.dispose();
  }
}

it('leaves Sather intact under a moderate surge, peels only base facing at the extreme, and the backwash drags the debris seaward', async () => {
  const moderate = await surge(1.3);
  expect(moderate.broken).toEqual([]);
  expect(moderate.displaced).toEqual([]);
  expect(moderate.peakInland).toBeLessThan(.05);
  const extreme = await surge(7);
  expect(extreme.broken.length).toBeGreaterThan(0);
  expect(extreme.broken.every(joint => /s1-clad-/.test(joint))).toBe(true);
  // The seaward face spalls first; freed stones then hand their load along the side walls.
  expect(extreme.broken.some(joint => /s1-clad-s/.test(joint))).toBe(true);
  expect(extreme.peakInland).toBeGreaterThan(20);
  expect(extreme.peakInland - extreme.endInland).toBeGreaterThan(10);
  expect(extreme.finite).toBe(true);
}, 120_000);
