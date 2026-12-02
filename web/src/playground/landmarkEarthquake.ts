import { BoundingBox, Mat4, Quat, Vec3, WORKBUFFER_UPDATE_ALWAYS } from 'playcanvas';
import type { GSplatComponent } from 'playcanvas';
import type { LandmarkMotionSpec } from './catalog';
import bridgeShader from './bridgeEarthquake.glsl?raw';
import { bridgeDamageAt, bridgeDamageStart, bridgePanel } from './bridgeDamage';
import earthquakeShader from './landmarkEarthquake.glsl?raw';

import type { Texture } from 'playcanvas';
import { grid, proxyScenario, quakeDuration } from './quakeProxy';
import { quakeFrameLimits, type LandmarkQuakeSim } from './landmarkQuakeSim';
import type { SandCastleQuakeSim } from './sandCastleQuakeSim';
import type { StructuralQuakeSim } from './structuralQuakeSim';
import { writeChunkPoses } from './quakeTexture';
import { chunksFromCells, chunksFromIds, createQuakeSortUpdater, nextSortInterval, sortFillBudgetMs, type QuakeSortUpdater } from './quakeSortCenters';
import type { QuakeSortRequest, QuakeSortResult } from './quakeSortWorker';
/** Live binding: lengthens above Mw 8 (see quakeProxy.quakeDurationFor). */
export { quakeDuration as earthquakeDuration };

export function earthquakeStatus(elapsed: number, firstBreak = proxyScenario().firstBreak) {
  if (elapsed >= quakeDuration) return 'Shaking complete. Replay or reset motion.';
  if (elapsed < firstBreak) return 'Ground shaking…';
  if (elapsed < Math.max(3.65, firstBreak + 1.2)) return 'Building breaking apart…';
  return 'Debris settling…';
}

/** Shader defines for per-splat body ids; the sand-grain effect is opt-in. */
export function landmarkShaderDefines(options: { bodyIds: boolean; grainScatter?: boolean }) {
  if (!options.bodyIds) return '#define RAPIER_CHUNKS\n';
  return '#define RAPIER_CHUNKS\n#define SPLAT_BODY_IDS\n' + (options.grainScatter ? '#define SAND_GRAINS\n' : '');
}

export interface LandmarkEarthquakeOptions {
  rubble?: boolean;
  bridge?: boolean;
  physics?: LandmarkQuakeSim | SandCastleQuakeSim | StructuralQuakeSim | null;
  poseTexture?: Texture | null;
  /** Per-splat body ids (uint16 in SOG order) for sand clumps or structural parts. */
  clumpIds?: Texture | null;
  /**
   * Sand castle only: released clumps scatter as ballistic grains and shrink.
   * Structural parts must leave this off so broken members fall as rigid blocks.
   */
  grainScatter?: boolean;
  /**
   * Keep the CPU depth sort in step with the quake (WebGL / CPU-sort renderer). The quake moves
   * splats in the work-buffer shader only, so the sorter would otherwise keep ordering them by
   * their rest positions. Omit on WebGPU, where the GPU sort reads the moved work buffer.
   */
  sortCenters?: {
    resource: { centers: Float32Array | null; centersVersion: number };
    node: { getWorldTransform(): { data: ArrayLike<number> } };
    /** Per-splat body ids (SOG order) when `clumpIds` is used. */
    ids?: Uint16Array | null;
    /** Off-main-thread transform (see quakeSortWorker.ts); falls back to a time-sliced main-thread fill. */
    createWorker?: (() => Worker) | null;
  } | null;
}

export interface QuakeSortStats {
  updates: number;
  /** Main-thread milliseconds spent on the last re-sort (excludes worker time). */
  lastCostMs: number;
  totalCostMs: number;
  worker: boolean;
}

export function createLandmarkEarthquake(
  splats: GSplatComponent,
  assetBounds: BoundingBox,
  rotationX: number,
  motion: LandmarkMotionSpec,
  rubbleOrOptions: boolean | LandmarkEarthquakeOptions = false,
  bridge = false,
) {
  const options: LandmarkEarthquakeOptions = typeof rubbleOrOptions === 'object'
    ? rubbleOrOptions
    : { rubble: rubbleOrOptions, bridge };
  const rubble = !!options.rubble;
  bridge = options.bridge ?? bridge;
  const physics = options.physics ?? null;
  const poseTexture = options.poseTexture ?? null;
  const clumpIds = options.clumpIds ?? null;
  const restWorkBufferUpdate = splats.workBufferUpdate;
  const shader = clumpIds ? landmarkShaderDefines({ bodyIds: true, grainScatter: !!options.grainScatter }) + earthquakeShader
    : physics ? '#define RAPIER_CHUNKS\n' + earthquakeShader
    : bridge ? bridgeShader
    : rubble ? '#define WESTMOUNT_RUBBLE\n' + earthquakeShader
    : earthquakeShader;
  const scenario = proxyScenario();
  const damageStart = bridge ? bridgeDamageStart(scenario.frames, scenario.hz) : Infinity;
  const frame = new Float32Array(4);
  // Meteor (and other still events) run the same assembly with no ground motion.
  let still = false;
  const meteorLight = new Float32Array(4);
  const deckPose = new Float32Array(3);
  function clearMeteorLight() {
    meteorLight[0] = meteorLight[1] = meteorLight[2] = meteorLight[3] = 0;
    splats.setParameter('uMeteorLight', meteorLight);
    splats.setParameter('uMeteorFlash', 0);
  }
  if (bridge) {
    splats.setParameter('uBridgePanel', new Float32Array([
      bridgePanel.station, bridgePanel.halfLength, bridgePanel.elevation, bridgePanel.top,
    ]));
  }
  const masonry = physics && 'cells' in physics.layout ? physics.layout : null;
  const cells = masonry?.cells ?? { x: grid.x, y: grid.y, z: grid.z };
  const halfWidth = masonry?.halfWidth ?? motion.halfWidth;
  const halfDepth = masonry?.halfDepth ?? motion.halfDepth;
  splats.setParameter('uQuakeGrid', new Float32Array([cells.x, cells.y, cells.z]));
  splats.setParameter('uQuakeStrainLimit', physics && 'strainLimit' in physics ? physics.strainLimit : scenario.strainLimit);
  function sampleFrame(time: number) {
    const sample = Math.min(time*scenario.hz, scenario.frames.length-1);
    const lo = Math.floor(sample);
    const a = scenario.frames[lo], b = scenario.frames[Math.min(lo+1,scenario.frames.length-1)];
    for (let i=0; i<4; i++) frame[i]=still ? 0 : a[i]+(b[i]-a[i])*(sample-lo);
    splats.setParameter('uQuakeFrame', frame);
    if (bridge) {
      const damage = bridgeDamageAt(time, damageStart);
      deckPose[0] = damage.drop;
      deckPose[1] = Math.sin(damage.angle / 2);
      deckPose[2] = Math.cos(damage.angle / 2);
      splats.setParameter('uBridgeDeckPose', deckPose);
    }
  }
  const bounds = new BoundingBox();
  bounds.setFromTransformedAabb(assetBounds, new Mat4().setFromEulerAngles(rotationX, 0, 0));
  const height = Math.max(bounds.getMax().z - motion.base[2], .001);
  splats.setParameter('uQuakeBaseHeight', new Float32Array([...motion.base, height]));
  splats.setParameter('uQuakeCell', new Float32Array([
    2 * halfWidth / cells.x,
    2 * halfDepth / cells.y,
    height / cells.z,
  ]));
  splats.setParameter('uQuakeHalfSpan', new Float32Array([halfWidth, halfDepth]));
  splats.setParameter('uQuakeShowTension', 0);
  if (physics && poseTexture) {
    writeChunkPoses(poseTexture, physics);
    splats.setParameter('uChunkPose', poseTexture);
    splats.setParameter('uChunkPoseSize', new Float32Array([poseTexture.width, 3]));
  }
  if (clumpIds) splats.setParameter('uClumpIds', clumpIds);

  // Room for fragments if the camera moves away from the intact building's bounds.
  const collapseBounds = assetBounds.clone();
  collapseBounds.halfExtents.addScalar(.65 * height);

  // Depth-sort centers that follow the bodies (see quakeSortCenters.ts).
  const sortSource = physics && poseTexture ? options.sortCenters ?? null : null;
  const restCenters = sortSource?.resource.centers ?? null;
  let sortUpdater: QuakeSortUpdater | null = null;
  let movedCenters: Float32Array | null = null;
  let nextSortAt = 0;
  let sortForce = true;
  const sortStats: QuakeSortStats = { updates: 0, lastCostMs: 0, totalCostMs: 0, worker: false };
  function ensureSortUpdater() {
    if (sortUpdater || !sortSource || !restCenters || !physics || !poseTexture) return sortUpdater;
    const model = sortSource.node.getWorldTransform().data;
    const count = restCenters.length / 3;
    const geometry = clumpIds && sortSource.ids
      ? chunksFromIds(sortSource.ids, count, poseTexture.width)
      : !clumpIds && masonry
        ? chunksFromCells(restCenters, model, motion.base, height, [halfWidth, halfDepth], cells, masonry.cellToChunk, poseTexture.width)
        : null;
    if (!geometry) return null;
    sortUpdater = createQuakeSortUpdater(restCenters, geometry, model, motion.base, 1e-4 * height);
    try {
      sortWorker = sortSource.createWorker?.() ?? null;
    } catch {
      sortWorker = null;
    }
    if (sortWorker) {
      sortStats.worker = true;
      sortWorker.onmessage = (event: MessageEvent<QuakeSortResult>) => onWorkerResult(event.data);
      const rest = restCenters.slice(), chunkOf = geometry.chunkOf.slice();
      sortWorker.postMessage({ kind: 'init', rest, chunkOf } satisfies QuakeSortRequest, [rest.buffer, chunkOf.buffer]);
    } else {
      movedCenters = new Float32Array(restCenters.length);
    }
    return sortUpdater;
  }
  let sortWorker: Worker | null = null;
  let jobId = 0, jobInFlight = 0;
  function onWorkerResult(result: QuakeSortResult) {
    if (result.id !== jobInFlight) { // stale (quake restarted): recycle and drop
      sortWorker?.postMessage({ kind: 'recycle', buffer: result.centers.buffer as ArrayBuffer } satisfies QuakeSortRequest, [result.centers.buffer]);
      return;
    }
    jobInFlight = 0;
    const started = performance.now();
    const previous = sortSource!.resource.centers;
    publishMoved(result.centers, result.minMax);
    // The engine copies centers when it sees the new version (next render), so the array it
    // held before this one is free to reuse.
    if (previous && previous !== restCenters && previous !== result.centers) {
      sortWorker?.postMessage({ kind: 'recycle', buffer: previous.buffer as ArrayBuffer } satisfies QuakeSortRequest, [previous.buffer]);
    }
    const cost = performance.now() - started + jobCost;
    sortStats.lastCostMs = cost;
    sortStats.totalCostMs += cost;
  }
  function publishMoved(centers: Float32Array, minMax: ArrayLike<number>) {
    sortSource!.resource.centers = centers;
    sortSource!.resource.centersVersion += 1; // the engine re-feeds its sort worker and re-sorts
    // Keep the sorter's depth range (placement AABB) around the debris.
    const lo = collapseBounds.getMin().clone(), hi = collapseBounds.getMax().clone();
    if (minMax[0] < lo.x || minMax[1] < lo.y || minMax[2] < lo.z || minMax[3] > hi.x || minMax[4] > hi.y || minMax[5] > hi.z) {
      const pad = .05 * height;
      collapseBounds.setMinMax(
        new Vec3(Math.min(lo.x, minMax[0] - pad), Math.min(lo.y, minMax[1] - pad), Math.min(lo.z, minMax[2] - pad)),
        new Vec3(Math.max(hi.x, minMax[3] + pad), Math.max(hi.y, minMax[4] + pad), Math.max(hi.z, minMax[5] + pad)));
      splats.customAabb = collapseBounds;
    }
    sortStats.updates += 1;
  }
  function publishCenters(centers: Float32Array | null) {
    if (!sortSource || !centers || sortSource.resource.centers === centers) return;
    sortSource.resource.centers = centers;
    sortSource.resource.centersVersion += 1; // the engine re-feeds its sort worker and re-sorts
  }
  // A re-sort is time-sliced: snapshot the body poses, transform a few hundred thousand splats
  // per frame (<= sortFillBudgetMs), then hand the finished array to the engine.
  let fillAt = -1, jobCost = 0;
  function updateSortCenters() {
    const now = performance.now();
    const updater = ensureSortUpdater();
    if (!updater || !physics) return;
    if (sortWorker) {
      if (jobInFlight || now < nextSortAt) return;
      const started = performance.now();
      const moved = updater.begin(physics, sortForce);
      jobCost = performance.now() - started;
      nextSortAt = now + nextSortInterval(jobCost, updater.count);
      if (!moved) return;
      sortForce = false;
      jobInFlight = ++jobId;
      sortWorker.postMessage({ kind: 'job', id: jobInFlight, affine: updater.snapshot.slice() } satisfies QuakeSortRequest);
      return;
    }
    if (!movedCenters) return;
    if (fillAt < 0) {
      if (now < nextSortAt) return;
      const started = performance.now();
      const moved = updater.begin(physics, sortForce);
      jobCost = performance.now() - started;
      if (!moved) { nextSortAt = now + nextSortInterval(jobCost, updater.count); return; }
      sortForce = false;
      fillAt = 0;
    }
    const started = performance.now();
    const step = 16_384;
    while (fillAt < updater.count) {
      const end = Math.min(updater.count, fillAt + step);
      updater.fill(movedCenters, fillAt, end);
      fillAt = end;
      if (performance.now() - started > sortFillBudgetMs) break;
    }
    jobCost += performance.now() - started;
    if (fillAt < updater.count) return;
    fillAt = -1;
    publishMoved(movedCenters, [...updater.min, ...updater.max]);
    sortStats.lastCostMs = jobCost;
    sortStats.totalCostMs += jobCost;
    nextSortAt = now + nextSortInterval(jobCost, updater.count);
  }
  function restoreSortCenters() {
    publishCenters(restCenters);
    sortForce = true;
    nextSortAt = 0;
    fillAt = -1;
    jobInFlight = 0; // a late worker result is recycled, not shown
  }

  let applied = false;
  const panelRotation = new Quat();
  const panelPivot = new Vec3(motion.base[0] + bridgePanel.station * motion.halfWidth,
    motion.base[1], motion.base[2] + bridgePanel.elevation * height);
  return {
    height,
    bridgeDamage(time: number) { return bridgeDamageAt(time, damageStart); },
    followBridge(point: Vec3, out: Vec3) {
      out.copy(point);
      if (!applied || !bridge) return;
      // Use the same displacement as the deck shader for an eye above the roadway.
      const station = (point.x - motion.base[0]) / motion.halfWidth;
      const mode = Math.cos(Math.max(-1, Math.min(1, station)) * Math.PI / 2);
      const elevation = Math.max(0, Math.min(1, (point.z - motion.base[2]) / height));
      const ramp = Math.min(1, elevation / .2);
      if (deckPose[0] > 0 && Math.abs(station - bridgePanel.station) < bridgePanel.halfLength) {
        panelRotation.set(0, deckPose[1], 0, deckPose[2]);
        out.sub(panelPivot);
        panelRotation.transformVector(out, out);
        out.add(panelPivot);
        out.z -= deckPose[0] * height;
      }
      out.x += frame[0] * height;
      out.y += height * (frame[1] + 2.6 * frame[2] * mode * ramp * ramp * (3 - 2 * ramp));
      out.z += .5 * height * frame[3] * mode * elevation;
    },
    setTensionView(enabled: boolean) {
      splats.setParameter('uQuakeShowTension', Number(enabled));
    },
    status(elapsed: number) {
      return earthquakeStatus(elapsed, physics ? physics.firstBreak : proxyScenario().firstBreak);
    },
    firstBreak() {
      return physics ? physics.firstBreak : proxyScenario().firstBreak;
    },
    physics,
    sortStats,
    /** Stops the sort worker and puts the rest centers back. */
    dispose() {
      splats.workBufferUpdate = restWorkBufferUpdate;
      restoreSortCenters();
      sortWorker?.terminate();
      sortWorker = null;
    },
    /**
     * Same pose-texture path, no ground motion: gravity and impulses
     * (a meteor strike, later external loads) move the bodies. Advance with update().
     */
    startStill() {
      splats.workBufferUpdate = WORKBUFFER_UPDATE_ALWAYS;
      still = true;
      physics?.start(0);
      if (physics && 'setDrive' in physics) (physics as { setDrive(drive: 'quake' | 'still'): void }).setDrive('still');
      restoreSortCenters();
      if (physics && poseTexture) writeChunkPoses(poseTexture, physics);
      sampleFrame(0);
      clearMeteorLight();
      splats.customAabb = collapseBounds;
      splats.setParameter('uQuakeTime', 0);
      splats.setWorkBufferModifier({ glsl: shader });
      applied = true;
    },
    start() {
      splats.workBufferUpdate = WORKBUFFER_UPDATE_ALWAYS;
      still = false;
      physics?.start();
      restoreSortCenters();
      if (physics && poseTexture) writeChunkPoses(poseTexture, physics);
      sampleFrame(0);
      clearMeteorLight();
      splats.customAabb = collapseBounds;
      splats.setParameter('uQuakeTime', 0);
      splats.setWorkBufferModifier({ glsl: shader });
      applied = true;
    },
    update(elapsed: number) {
      if (physics) {
        physics.advanceTo(Math.max(0, elapsed), quakeFrameLimits);
        if (poseTexture) writeChunkPoses(poseTexture, physics);
        if (applied) updateSortCenters();
      }
      sampleFrame(elapsed);
      splats.setParameter('uQuakeTime', physics ? elapsed : Math.min(elapsed, quakeDuration));
    },
    reset() {
      splats.workBufferUpdate = restWorkBufferUpdate;
      still = false;
      physics?.start();
      if (physics && poseTexture) writeChunkPoses(poseTexture, physics);
      restoreSortCenters();
      clearMeteorLight();
      if (!applied) return;
      splats.setWorkBufferModifier(null);
      splats.customAabb = null;
      applied = false;
    },
  };
}
