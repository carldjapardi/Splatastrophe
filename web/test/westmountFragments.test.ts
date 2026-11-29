import { BoundingBox, Vec3 } from 'playcanvas';
import type { GSplatComponent } from 'playcanvas';
import { expect, it, vi } from 'vitest';
import { createLandmarkEarthquake } from '../src/playground/landmarkEarthquake';

it('selects the baked fragment shader only when the active scene has a matching map', () => {
  const splats = { customAabb: null, setParameter: vi.fn(), setWorkBufferModifier: vi.fn() };
  for (const hasMap of [true, false]) {
    const quake = createLandmarkEarthquake(splats as unknown as GSplatComponent,
      new BoundingBox(new Vec3(0, 0, 2), new Vec3(2, 1, 2)), 0,
      { base: [0, 0, 0], halfWidth: 2, halfDepth: 1, bounceHeight: .2 }, hasMap);
    quake.start();
    const shader = splats.setWorkBufferModifier.mock.lastCall![0].glsl;
    expect(shader.startsWith('#define WESTMOUNT_RUBBLE')).toBe(hasMap);
    quake.reset();
    expect(splats.setWorkBufferModifier).toHaveBeenLastCalledWith(null);
  }
});
