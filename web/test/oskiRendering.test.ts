import { expect, it } from 'vitest';
import { BoundingBox, Vec3, WORKBUFFER_UPDATE_ALWAYS, WORKBUFFER_UPDATE_AUTO } from 'playcanvas';
import type { GSplatComponent } from 'playcanvas';
import { createLandmarkEarthquake } from '../src/playground/landmarkEarthquake';

it('keeps animated geometry refreshing across CPU sort rebuilds and restores the idle policy', () => {
  const splats = {
    workBufferUpdate: WORKBUFFER_UPDATE_AUTO,
    setParameter() {}, setWorkBufferModifier() {},
  } as unknown as GSplatComponent;
  const quake = createLandmarkEarthquake(splats, new BoundingBox(new Vec3(0, 0, .5), new Vec3(.1, .1, .5)), 0,
    {base: [0, 0, 0], halfWidth: .1, halfDepth: .1, bounceHeight: .1});
  quake.startStill();
  expect(splats.workBufferUpdate).toBe(WORKBUFFER_UPDATE_ALWAYS);
  quake.update(1);
  expect(splats.workBufferUpdate).toBe(WORKBUFFER_UPDATE_ALWAYS);
  quake.reset();
  expect(splats.workBufferUpdate).toBe(WORKBUFFER_UPDATE_AUTO);
  quake.start();
  expect(splats.workBufferUpdate).toBe(WORKBUFFER_UPDATE_ALWAYS);
  quake.dispose();
  expect(splats.workBufferUpdate).toBe(WORKBUFFER_UPDATE_AUTO);
});
