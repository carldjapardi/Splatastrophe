import { BoundingBox, Vec3 } from 'playcanvas';
import type { Application, GSplatComponent } from 'playcanvas';
import { afterEach, expect, it, vi } from 'vitest';
import { createLandmarkEarthquake, earthquakeDuration } from '../src/playground/landmarkEarthquake';
import { bindBuildingMotion } from '../src/playground/landmarkMotion';
import type { LandmarkMotionSpec } from '../src/playground/catalog';

const motion: LandmarkMotionSpec = { base: [0, 0, 0], halfWidth: 2, halfDepth: 1, bounceHeight: .4 };

afterEach(() => vi.unstubAllGlobals());

it('sets up the shader in world coordinates and restores the original splats on reset', () => {
  const splats = { customAabb: null, setParameter: vi.fn(), setWorkBufferModifier: vi.fn() };
  const bounds = new BoundingBox(new Vec3(0, -2, 0), new Vec3(2, 2, 1));
  const earthquake = createLandmarkEarthquake(splats as unknown as GSplatComponent, bounds, -90, motion);

  expect(splats.setParameter).toHaveBeenCalledWith('uQuakeBaseHeight', new Float32Array([0, 0, 0, 4]));
  earthquake.reset();
  expect(splats.setWorkBufferModifier).not.toHaveBeenCalled();

  earthquake.start();
  expect(splats.customAabb).toBeInstanceOf(BoundingBox);
  expect(splats.setWorkBufferModifier).toHaveBeenLastCalledWith({ glsl: expect.stringContaining('modifySplatCenter') });
  earthquake.update(earthquakeDuration + 1);
  expect(splats.setParameter).toHaveBeenLastCalledWith('uQuakeTime', earthquakeDuration);
  earthquake.reset();
  expect(splats.customAabb).toBeNull();
  expect(splats.setWorkBufferModifier).toHaveBeenLastCalledWith(null);
  expect(bounds.halfExtents).toEqual(new Vec3(2, 2, 1));
});

it('holds the final rubble, allows replay, and clears it before a different motion', () => {
  const status = { textContent: '' };
  const buttons = new Map(['bounce', 'sway', 'earthquake', 'motion-reset'].map((name) => [
    '#landmark-' + name, Object.assign(new EventTarget(), { setAttribute: vi.fn(), removeAttribute: vi.fn() }),
  ]));
  vi.stubGlobal('document', { querySelector: (selector: string) =>
    selector === '#landmark-motion-status' ? status : buttons.get(selector) });
  const click = (name: string) => buttons.get('#landmark-' + name)!.dispatchEvent(new Event('click'));
  let tick!: (delta: number) => void;
  const off = vi.fn();
  const app = { on: (_name: string, update: (delta: number) => void) => { tick = update; return { off }; } };
  const earthquake = { start: vi.fn(), update: vi.fn(), reset: vi.fn() };
  const viewer = bindBuildingMotion(app as unknown as Application, motion, vi.fn(), {}, earthquake);

  click('earthquake');
  expect(status.textContent).toMatch(/shaking/);
  earthquake.reset.mockClear();
  click('bounce');
  tick(1.4);
  expect(status.textContent).toMatch(/breaking apart/);
  tick(earthquakeDuration);
  expect(status.textContent).toMatch(/Shaking complete/);
  expect(earthquake.reset).not.toHaveBeenCalled();
  expect(buttons.get('#landmark-earthquake')?.removeAttribute).toHaveBeenLastCalledWith('aria-disabled');

  click('earthquake');
  expect(earthquake.start).toHaveBeenCalledTimes(2);
  click('motion-reset');
  expect(status.textContent).toBe('Building at rest.');
  earthquake.update.mockClear();
  tick(1);
  expect(earthquake.update).not.toHaveBeenCalled();

  click('earthquake');
  tick(earthquakeDuration);
  earthquake.reset.mockClear();
  click('sway');
  expect(earthquake.reset).toHaveBeenCalledOnce();
  expect(status.textContent).toMatch(/Swaying/);
  viewer.dispose();
  expect(off).toHaveBeenCalledOnce();
});

it('can switch the tension view without restarting or disturbing the ongoing collapse', () => {
  const splats = { customAabb: null, setParameter: vi.fn(), setWorkBufferModifier: vi.fn() };
  const earthquake = createLandmarkEarthquake(
    splats as unknown as GSplatComponent,
    new BoundingBox(new Vec3(0, 0, 2), new Vec3(2, 1, 2)),
    0,
    motion,
  );

  expect(splats.setParameter).toHaveBeenCalledWith('uQuakeShowTension', 0);
  earthquake.setTensionView(true);
  expect(splats.setParameter).toHaveBeenLastCalledWith('uQuakeShowTension', 1);
  expect(splats.setWorkBufferModifier).not.toHaveBeenCalled();

  earthquake.start();
  earthquake.update(1.6);
  splats.setParameter.mockClear();
  earthquake.setTensionView(false);
  expect(splats.setParameter.mock.calls).toEqual([['uQuakeShowTension', 0]]);
  expect(splats.setWorkBufferModifier).toHaveBeenCalledOnce();
});

import { fiberStrain, simulateProxy } from '../src/playground/quakeProxy';

it('keeps the weak case intact and releases cells by tension or loss of support in the strong case', () => {
  expect(simulateProxy(.1).release.every(t => !Number.isFinite(t))).toBe(true);
  const normal=simulateProxy(), finer=simulateProxy(1,480);
  const failed=Array.from(normal.release.keys()).filter(i=>Number.isFinite(normal.release[i]));
  expect(failed.length).toBeGreaterThan(0);
  expect(failed.length).toBeLessThan(normal.release.length);
  expect(failed.some(i=>normal.supportLost[i])).toBe(true);
  expect(failed.some(i=>!normal.supportLost[i])).toBe(true);
  expect(Array.from(finer.release.keys()).filter(i=>Number.isFinite(finer.release[i]))).toEqual(failed);
  expect(Math.abs(Math.min(...normal.release)-Math.min(...finer.release))).toBeLessThan(.01);
  expect(fiberStrain(-1,0,0,.02,0)).toBeCloseTo(.03);
  expect(fiberStrain(1,0,0,.02,0)).toBe(0);
});

import { setMagnitude, proxyScenario, scenarioPga } from '../src/playground/quakeProxy';
import { bridgeDamageAt, bridgeDamageStart } from '../src/playground/bridgeDamage';

it('keeps the bridge whole under milder shaking and leaves a dropped section after the extreme case', () => {
  try {
    setMagnitude(7.5);
    const mild = proxyScenario();
    expect(bridgeDamageAt(4.8, bridgeDamageStart(mild.frames, mild.hz))).toEqual({ phase: 'sway', drop: 0, angle: 0 });
    setMagnitude(8);
    const strong = proxyScenario();
    const first = bridgeDamageStart(strong.frames, strong.hz);
    expect(bridgeDamageAt(0, first).drop).toBe(0);
    const sag = bridgeDamageAt(first + .2, first);
    const fall = bridgeDamageAt(first + .7, first);
    const settled = bridgeDamageAt(4.8, first);
    expect(sag.phase).toBe('sag');
    expect(fall.phase).toBe('fall');
    expect(settled.phase).toBe('settled');
    expect(sag.drop).toBeGreaterThan(0);
    expect(fall.drop).toBeGreaterThan(sag.drop);
    expect(settled.drop).toBeGreaterThan(fall.drop);
    expect(bridgeDamageAt(10, first)).toEqual(settled);
  } finally { setMagnitude(6.5); }
});

it('increases reference-site loading and distinguishes intact and damaged scenarios', () => {
  try {
    setMagnitude(4);
    const low=scenarioPga();
    expect(Number.isFinite(proxyScenario().firstBreak)).toBe(false);
    setMagnitude(8);
    expect(scenarioPga()).toBeGreaterThan(low);
    expect(Number.isFinite(proxyScenario().firstBreak)).toBe(true);
  } finally { setMagnitude(6.5); }
});
