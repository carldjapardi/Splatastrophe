import { BoundingBox, Mat4 } from 'playcanvas';
import type { GSplatComponent } from 'playcanvas';
import type { LandmarkMotionSpec } from './catalog';
import bridgeShader from './bridgeEarthquake.glsl?raw';
import earthquakeShader from './landmarkEarthquake.glsl?raw';

import { grid, proxyScenario, quakeDuration } from './quakeProxy';
export const earthquakeDuration = quakeDuration;

export function earthquakeStatus(elapsed: number, bridge = false) {
  if (elapsed >= earthquakeDuration) return 'Shaking complete. Replay or reset motion.';
  if (bridge) return 'Suspended span swaying…';
  if (elapsed < proxyScenario().firstBreak) return 'Ground shaking…';
  if (elapsed < 3.65) return 'Building breaking apart…';
  return 'Debris settling…';
}

export function createLandmarkEarthquake(
  splats: GSplatComponent,
  assetBounds: BoundingBox,
  rotationX: number,
  motion: LandmarkMotionSpec,
  rubble = false,
  bridge = false,
) {
  const shader = bridge ? bridgeShader : rubble ? '#define WESTMOUNT_RUBBLE\n' + earthquakeShader : earthquakeShader;
  const scenario = proxyScenario();
  const frame = new Float32Array(4);
  splats.setParameter('uQuakeGrid', new Float32Array([grid.x, grid.y, grid.z]));
  splats.setParameter('uQuakeStrainLimit', scenario.strainLimit);
  function sampleFrame(time: number) {
    const sample = Math.min(time*scenario.hz, scenario.frames.length-1);
    const lo = Math.floor(sample);
    const a = scenario.frames[lo], b = scenario.frames[Math.min(lo+1,scenario.frames.length-1)];
    for (let i=0; i<4; i++) frame[i]=a[i]+(b[i]-a[i])*(sample-lo);
    splats.setParameter('uQuakeFrame', frame);
  }
  const bounds = new BoundingBox();
  bounds.setFromTransformedAabb(assetBounds, new Mat4().setFromEulerAngles(rotationX, 0, 0));
  const height = Math.max(bounds.getMax().z - motion.base[2], .001);
  splats.setParameter('uQuakeBaseHeight', new Float32Array([...motion.base, height]));
  splats.setParameter('uQuakeCell', new Float32Array([
    2 * motion.halfWidth / grid.x,
    2 * motion.halfDepth / grid.y,
    height / grid.z,
  ]));
  splats.setParameter('uQuakeHalfSpan', new Float32Array([motion.halfWidth, motion.halfDepth]));
  splats.setParameter('uQuakeShowTension', 0);

  // Room for fragments if the camera moves away from the intact building's bounds.
  const collapseBounds = assetBounds.clone();
  collapseBounds.halfExtents.addScalar(.65 * height);

  let applied = false;
  return {
    setTensionView(enabled: boolean) {
      splats.setParameter('uQuakeShowTension', Number(enabled));
    },
    start() {
      sampleFrame(0);
      splats.customAabb = collapseBounds;
      splats.setParameter('uQuakeTime', 0);
      splats.setWorkBufferModifier({ glsl: shader });
      applied = true;
    },
    update(elapsed: number) {
      sampleFrame(elapsed);
      splats.setParameter('uQuakeTime', Math.min(elapsed, earthquakeDuration));
    },
    reset() {
      if (!applied) return;
      splats.setWorkBufferModifier(null);
      splats.customAabb = null;
      applied = false;
    },
  };
}
