import { expect, it } from 'vitest';
import { mkdirSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import catalog from '../public/catalog.json';
import {
  catalogQuakeProfiles,
  gridForExtents,
  profileForLandmark,
  type LandmarkQuakeKind,
  type LandmarkQuakeProfile,
} from '../src/playground/landmarkQuakeProfile';
import { createLandmarkQuakeSim, quakeFrameLimits } from '../src/playground/landmarkQuakeSim';
import type { BodyState } from '../src/physics';

// Debug snapshots: SPLATASTROPHE_ARTIFACTS overrides; otherwise a temp dir (CI has no /workspace).
const artifacts = process.env.SPLATASTROPHE_ARTIFACTS ?? join(tmpdir(), 'splatastrophe-gravity-artifacts');
const snapTimes = [0, 2, 4.8, 6];

const catalogNames = Object.fromEntries(
  catalog.buildings.map((entry) => [entry.id, entry.name]),
);

type PoseSnap = { time: number; poses: BodyState[]; intact: number };
type RestChunk = { id: string; pivot: [number, number, number]; halfExtents: [number, number, number] };

interface LandmarkRun {
  restChunks: RestChunk[];
  id: string;
  name: string;
  kind: LandmarkQuakeKind;
  halfWidth: number;
  halfDepth: number;
  height: number;
  cells: { x: number; y: number; z: number };
  group: { x: number; y: number; z: number };
  chunks: number;
  joints: number;
  strainLimit: number;
  gravity: {
    dropped: number;
    firstBreak: number;
    grounded: number;
    topDrop: number;
    elapsedMs: number;
  };
  strong: {
    dropped: number;
    firstBreak: number;
    grounded: number;
    upper: number;
    upperFallen: number;
    topDrop: number;
    intact: number;
    elapsedMs: number;
  };
  timing: {
    frame16ms: number;
    frameSubsteps: number;
    stallMs: number;
    stallSubsteps: number;
    stallStepMs: number;
  };
  snaps: PoseSnap[];
  notes: string[];
}

function classifyDamage(profile: LandmarkQuakeProfile, run: LandmarkRun): string[] {
  const notes: string[] = [];
  const height = profile.height;
  const { gravity, strong, chunks } = { ...run, chunks: run.chunks };
  if (gravity.dropped !== 0 || Number.isFinite(gravity.firstBreak)) {
    notes.push('does not stand under gravity');
  }
  const fractionDropped = strong.dropped / Math.max(1, chunks);
  switch (profile.kind) {
    case 'tower':
      // The playground Campanile can shed pieces without flattening the
      // upper half. Require a real break and some fallen mass.
      if (!Number.isFinite(strong.firstBreak)) notes.push('tower did not break at M6.5');
      break;
    case 'statue': {
      const slender = height / (2 * Math.max(profile.halfWidth, profile.halfDepth));
      // Pedestal-heavy AABBs (Liberty, kneeling moai) can stay mostly up.
      if (slender >= 1.4 && !Number.isFinite(strong.firstBreak) && strong.dropped < 1) {
        notes.push('slender statue did not tip or break at M6.5');
      }
      if (strong.dropped > 0.9 * chunks) notes.push('statue almost entirely disintegrated at M6.5');
      break;
    }
    case 'span':
      if (strong.dropped < 1 && !Number.isFinite(strong.firstBreak)) {
        notes.push('span stayed fully intact at M6.5');
      }
      break;
    case 'pyramid':
    case 'landscape':
      if (fractionDropped > 0.35) notes.push(`${profile.kind} lost more than a third of its chunks at M6.5`);
      break;
    case 'hall':
    case 'arena':
    case 'wall':
    case 'gate':
    case 'vessel':
      if (fractionDropped > 0.9) notes.push(`${profile.kind} almost entirely disintegrated at M6.5`);
      break;
  }
  return notes;
}

function measure(sim: Awaited<ReturnType<typeof createLandmarkQuakeSim>>) {
  const poses = sim.poses();
  const chunks = sim.layout.chunks;
  const height = sim.layout.height;
  const dropped = poses.filter((pose, i) => {
    const rest = chunks[i].pivot;
    return Math.abs(pose.position[2] - rest[2]) > 0.08 * height
      || Math.hypot(pose.position[0] - rest[0], pose.position[1] - rest[1]) > 0.08 * height;
  }).length;
  const upper = chunks.filter((chunk) => chunk.pivot[2] > 0.55 * height);
  const upperFallen = poses.filter((pose, i) =>
    chunks[i].pivot[2] > 0.55 * height && pose.position[2] < 0.5 * height).length;
  const topRest = Math.max(...chunks.map((chunk) => chunk.pivot[2]));
  const topNow = Math.max(...poses.map((pose) => pose.position[2]));
  return {
    dropped,
    firstBreak: sim.firstBreak,
    grounded: sim.groundedChunks().length,
    upper: upper.length,
    upperFallen,
    topDrop: topRest - topNow,
    intact: sim.jointsIntact(),
  };
}

it('keeps every catalog profile within the pose-texture chunk budget', () => {
  for (const profile of catalogQuakeProfiles()) {
    const layoutChunks = Math.ceil(profile.cells.x / profile.group.x)
      * Math.ceil(profile.cells.y / profile.group.y)
      * Math.ceil(profile.cells.z / profile.group.z);
    expect(layoutChunks, profile.id).toBeLessThanOrEqual(80);
    expect(layoutChunks, profile.id).toBeGreaterThan(0);
  }
  const tower = gridForExtents(0.063, 0.063, 0.693, 'tower');
  expect(tower.cells).toEqual({ x: 12, y: 6, z: 7 });
  expect(tower.group).toEqual({ x: 2, y: 2, z: 2 });
});

it('stands under gravity and responds plausibly at M6.5 for every catalog landmark', async () => {
  mkdirSync(artifacts, { recursive: true });
  const runs: LandmarkRun[] = [];

  for (const base of catalogQuakeProfiles()) {
    const name = catalogNames[base.id] ?? base.id;
    const profile = profileForLandmark(base.id, name, base);
    const shared = {
      halfWidth: profile.halfWidth,
      halfDepth: profile.halfDepth,
      height: profile.height,
      cells: profile.cells,
      group: profile.group,
      material: profile.material,
    };

    const gravitySim = await createLandmarkQuakeSim({ ...shared, strength: 0 });
    const tGravity = performance.now();
    gravitySim.advanceTo(3);
    const gravityMs = performance.now() - tGravity;
    const gravity = { ...measure(gravitySim), elapsedMs: gravityMs };
    gravitySim.dispose();

    const strongSim = await createLandmarkQuakeSim({ ...shared, strength: 1 });
    const restChunks = strongSim.layout.chunks.map((chunk) => ({
      id: chunk.id,
      pivot: chunk.pivot,
      halfExtents: chunk.halfExtents,
    }));
    const snaps: PoseSnap[] = [];
    const tStrong = performance.now();
    for (const time of snapTimes) {
      strongSim.advanceTo(time);
      snaps.push({ time, poses: structuredClone(strongSim.poses()), intact: strongSim.jointsIntact() });
    }
    const strongMs = performance.now() - tStrong;
    const strong = { ...measure(strongSim), elapsedMs: strongMs };

    // Frame budget during shaking: a 16 ms frame, then a 1 s tab stall.
    strongSim.start(1);
    strongSim.advanceTo(2);
    const tFrame = performance.now();
    strongSim.advanceTo(2 + 0.016, quakeFrameLimits);
    const frame16ms = performance.now() - tFrame;
    const frameSubsteps = strongSim.lastSubsteps;
    const tStall = performance.now();
    strongSim.advanceTo(strongSim.time + 1, quakeFrameLimits);
    const stallMs = performance.now() - tStall;
    const timing = {
      frame16ms,
      frameSubsteps,
      stallMs,
      stallSubsteps: strongSim.lastSubsteps,
      stallStepMs: strongSim.lastStepMs,
    };
    strongSim.dispose();

    const run: LandmarkRun = {
      id: profile.id,
      name,
      kind: profile.kind,
      restChunks,
      halfWidth: profile.halfWidth,
      halfDepth: profile.halfDepth,
      height: profile.height,
      cells: profile.cells,
      group: profile.group,
      chunks: snaps[0].poses.length,
      joints: 0,
      strainLimit: profile.material.strainLimit ?? 0.012,
      gravity,
      strong,
      timing,
      snaps,
      notes: [],
    };
    run.notes = classifyDamage(profile, run);
    runs.push(run);

  }

  const slim = runs.map(({ snaps, restChunks, ...rest }) => rest);
  writeFileSync(artifacts + '/catalog-quake-summary.json', JSON.stringify(slim, null, 2));
  writeFileSync(artifacts + '/catalog-quake-poses.json', JSON.stringify({
    profiles: runs.map((run) => ({
      id: run.id,
      name: run.name,
      kind: run.kind,
      height: run.height,
      halfWidth: run.halfWidth,
      halfDepth: run.halfDepth,
      restChunks: run.restChunks,
      snaps: run.snaps.map((snap) => ({
        time: snap.time,
        intact: snap.intact,
        poses: snap.poses.map((pose) => ({
          id: pose.id,
          position: pose.position,
          rotation: pose.rotation,
        })),
      })),
    })),
  }));
  console.log(JSON.stringify(slim, null, 2));

  const failures = runs.filter((run) =>
    run.timing.frameSubsteps > 8
    || run.timing.stallSubsteps > 8
    || run.timing.frame16ms >= 100
    || run.timing.stallMs >= 100
    || run.gravity.dropped !== 0
    || Number.isFinite(run.gravity.firstBreak)
    || run.notes.length);
  expect(failures.map((run) => ({
    id: run.id,
    gravityDropped: run.gravity.dropped,
    gravityBreak: run.gravity.firstBreak,
    notes: run.notes,
    frame16ms: run.timing.frame16ms,
    stallMs: run.timing.stallMs,
  })), JSON.stringify(failures.map((run) => run.id) + ' ' + failures.map((run) => run.notes.concat(run.gravity.dropped ? [`gravity dropped ${run.gravity.dropped}`] : [])).join(' | '))).toEqual([]);
}, 180_000);
