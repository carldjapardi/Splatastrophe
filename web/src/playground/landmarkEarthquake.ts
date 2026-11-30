import { BoundingBox, Mat4, Quat, Vec3 } from 'playcanvas';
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
  const shader = clumpIds ? landmarkShaderDefines({ bodyIds: true, grainScatter: !!options.grainScatter }) + earthquakeShader
    : physics ? '#define RAPIER_CHUNKS\n' + earthquakeShader
    : bridge ? bridgeShader
    : rubble ? '#define WESTMOUNT_RUBBLE\n' + earthquakeShader
    : earthquakeShader;
  const scenario = proxyScenario();
  const damageStart = bridge ? bridgeDamageStart(scenario.frames, scenario.hz) : Infinity;
  const frame = new Float32Array(4);
  const deckPose = new Float32Array(3);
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
    for (let i=0; i<4; i++) frame[i]=a[i]+(b[i]-a[i])*(sample-lo);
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
    start() {
      physics?.start();
      if (physics && poseTexture) writeChunkPoses(poseTexture, physics);
      sampleFrame(0);
      splats.customAabb = collapseBounds;
      splats.setParameter('uQuakeTime', 0);
      splats.setWorkBufferModifier({ glsl: shader });
      applied = true;
    },
    update(elapsed: number) {
      if (physics) {
        physics.advanceTo(Math.max(0, elapsed), quakeFrameLimits);
        if (poseTexture) writeChunkPoses(poseTexture, physics);
      }
      sampleFrame(elapsed);
      splats.setParameter('uQuakeTime', physics ? elapsed : Math.min(elapsed, quakeDuration));
    },
    reset() {
      physics?.start();
      if (physics && poseTexture) writeChunkPoses(poseTexture, physics);
      if (!applied) return;
      splats.setWorkBufferModifier(null);
      splats.customAabb = null;
      applied = false;
    },
  };
}
