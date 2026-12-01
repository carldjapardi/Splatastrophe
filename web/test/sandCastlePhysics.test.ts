import catalog from '../public/catalog.json';
import { parseCatalog } from '../src/playground/catalog';
import {
  SAND_CASTLE_LAYOUT_PATH,
  createSandCastleAssembly,
  sandCastleLayout,
  sandCastleMaterial,
} from '../src/playground/sandCastlePhysics';
import { afterAll, describe, expect, it } from 'vitest';

const sim = await createSandCastleAssembly();
afterAll(() => sim.dispose());

describe('sand castle catalog physics', () => {
  it('registers the volume-filled asset and clump layout', () => {
    const entries = parseCatalog(catalog);
    const castle = entries.find((entry) => entry.id === 'sand-castle');
    expect(castle?.fixture).toBe('static-sog');
    if (castle?.fixture !== 'static-sog') throw new Error('expected a landmark');
    expect(castle.asset).toBe('models/sand-castle-surface-aeb06885b0a1.sog');
    expect(castle.physics).toEqual({ kind: 'sand-clumps', layout: SAND_CASTLE_LAYOUT_PATH, splatIds: 'models/sand-castle-clump-ids.bin' });
    expect(entries.filter((entry) => entry.fixture === 'static-sog' && entry.physics?.kind === 'sand-clumps').map((entry) => entry.id)).toEqual(['sand-castle']);
  });

  it('rejects an unknown physics kind or layout path', () => {
    const landmark = catalog.buildings.find((entry) => entry.id === 'sand-castle')!;
    expect(() => parseCatalog({
      schemaVersion: 1,
      buildings: [{ ...landmark, physics: { kind: 'masonry-chunks', layout: SAND_CASTLE_LAYOUT_PATH } }],
    })).toThrow(/physics kind/);
    expect(() => parseCatalog({
      schemaVersion: 1,
      buildings: [{ ...landmark, physics: { kind: 'sand-clumps', layout: 'models/../secret.json' } }],
    })).toThrow(/layout path/);
    expect(() => parseCatalog({
      schemaVersion: 1,
      buildings: [{ ...landmark, physics: { kind: 'sand-clumps', layout: SAND_CASTLE_LAYOUT_PATH, splatIds: 'models/../ids.bin' } }],
    })).toThrow(/splat id path/);
  });
});

describe('sand castle clump assembly', () => {
  it('packs many small clumps instead of coarse 2×2×2 chunks', () => {
    expect(sandCastleLayout.spacing).toBeGreaterThanOrEqual(0.35);
    expect(sandCastleLayout.spacing).toBeLessThanOrEqual(0.5);
    expect(sandCastleLayout.count).toBeGreaterThan(2000);
    expect(sandCastleLayout.count).toBeLessThan(12000);
    expect(sim.clumpCount).toBe(sandCastleLayout.count);
    expect(sim.jointCount).toBeGreaterThanOrEqual(sandCastleLayout.jointCount);
    expect(sandCastleLayout.halfExtents[0]).toBeCloseTo(0.5 * sandCastleLayout.spacing * 0.98, 5);
    expect(sandCastleLayout.halfExtents[0] * 2).toBeLessThan(1.05);
    const castleHeight = sandCastleLayout.aabb.max[2] - sandCastleLayout.aabb.min[2];
    expect(2 * sandCastleLayout.halfExtents[2] / castleHeight).toBeLessThan(0.08);
    expect((sandCastleLayout.surfaceCount ?? sandCastleLayout.count)).toBeLessThan(sandCastleLayout.count);
    expect(sandCastleMaterial.strainLimit).toBeLessThan(0.012);
    expect(sandCastleMaterial.shearStrainLimit).toBeLessThan(sandCastleMaterial.strainLimit);
    expect(sandCastleMaterial.cohesion).toBeLessThan(1);
    expect(sandCastleMaterial.chunkGroup).toMatch(/clumps/);
  });

  it('stands under gravity, then crumbles under a ground shake', () => {
    sim.reset();
    sim.assembly.wakeAll();
    const restBroken: string[] = [];
    for (let i = 0; i < 60; i++) restBroken.push(...sim.step(sim.material.fixedTimestep));
    const intactAtRest = sim.assembly.getJoints().filter((joint) => joint.intact).length;
    expect(restBroken.length).toBeLessThan(80);
    expect(intactAtRest).toBeGreaterThan(sim.jointCount * 0.9);
    sim.assembly.sleepIdle();
    expect(sim.assembly.sleepingCount()).toBeGreaterThan(sim.clumpCount * 0.6);

    const shakeBroken: string[] = [];
    const dt = sim.material.fixedTimestep;
    for (let i = 0; i < 90; i++) {
      const t = i * dt;
      sim.assembly.setGroundTranslation(0.11 * Math.sin(2 * Math.PI * 2.4 * t), 0, -8);
      shakeBroken.push(...sim.step(dt));
    }
    expect(new Set(shakeBroken).size).toBeGreaterThan(200);
  }, 120_000);

  it('steps a couple thousand clumps in real-time range and records the timing', () => {
    const dt = sim.material.fixedTimestep;
    sim.reset();
    sim.assembly.wakeAll();
    for (let i = 0; i < 45; i++) sim.step(dt);
    sim.assembly.sleepIdle();
    sim.assembly.sleepAll();
    const settleSleeping = sim.assembly.sleepingCount();

    const quiet: number[] = [];
    for (let i = 0; i < 60; i++) {
      const start = performance.now();
      sim.step(dt);
      quiet.push(performance.now() - start);
    }
    const sleepingAfterQuiet = sim.assembly.sleepingCount();

    const active: number[] = [];
    const worldMs: number[] = [];
    const breakMs: number[] = [];
    for (let i = 0; i < 60; i++) {
      const t = i * dt;
      sim.assembly.setGroundTranslation(0.09 * Math.sin(2 * Math.PI * 2.4 * t), 0, -8);
      const start = performance.now();
      sim.step(dt);
      active.push(performance.now() - start);
      worldMs.push(sim.assembly.lastStepProfile.worldMs);
      breakMs.push(sim.assembly.lastStepProfile.breakMs);
    }

    const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
    const max = (values: number[]) => Math.max(...values);
    const report = {
      clumpCount: sim.clumpCount,
      jointCount: sim.jointCount,
      spacing_m: sandCastleLayout.spacing,
      timestep_s: dt,
      frequency_hz: 1 / dt,
      settleSleeping,
      quietMeanMs: mean(quiet),
      quietMaxMs: max(quiet),
      activeMeanMs: mean(active),
      activeMaxMs: max(active),
      worldMeanMs: mean(worldMs),
      breakMeanMs: mean(breakMs),
      sleepingAfterQuiet,
    };
    console.log('sand-castle physics step', report);
    // A sleeping, standing castle should be well under a 60 Hz frame.
    expect(report.quietMeanMs).toBeLessThan(8);
    // Crumbling is heavier; stay inside a 30–60 fps budget on this box (shared CI runners are
    // slower and noisier, so they get headroom).
    expect(report.activeMeanMs).toBeLessThan(process.env.CI ? 40 : 28);
  }, 120_000);
});
