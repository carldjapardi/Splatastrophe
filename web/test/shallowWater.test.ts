import { expect, it } from 'vitest';
import { coastalWave, gravity, ShallowWater, shoreStation } from '../src/playground/shallowWater';

it('preserves an undisturbed sloping shoreline including dry cells', () => {
  const water = new ShallowWater(Float64Array.from({length: 100}, (_,i) => -1 + i/75), 2);
  const expected = water.depth.slice();
  water.advance(8);
  expect(Math.max(...water.depth.map((h,i) => Math.abs(h-expected[i])))).toBeLessThan(1e-10);
  expect(Math.max(...water.discharge.map(Math.abs))).toBeLessThan(1e-10);
});
it('propagates a small long wave at sqrt(gh) and conserves water volume', () => {
  const water = new ShallowWater(new Float64Array(420).fill(-4), 1);
  for (let i=0; i<420; i++) {
    const rise = 0.01 * Math.exp(-0.5*((i-180)/12)**2);
    water.depth[i] += rise;
    water.discharge[i] = Math.sqrt(gravity*4) * rise;
  }
  const volume = water.depth.reduce((a,b) => a+b);
  water.advance(12);
  const peak = water.depth.indexOf(Math.max(...water.depth));
  expect(Math.abs((peak-180)/12 - Math.sqrt(gravity*4))).toBeLessThan(0.15);
  expect(water.depth.reduce((a,b) => a+b)).toBeCloseTo(volume, 8);
});
it('wets the initially dry landmark station then draws down', () => {
  const water = coastalWave(), i = shoreStation/water.dx;
  let peak=0;
  expect(water.depth[i]).toBe(0);
  for (let t=0;t<150;t++) {
    water.advance(1);
    peak=Math.max(peak,water.depth[i]);
  }
  expect(peak).toBeGreaterThan(0.1);
  expect(water.depth[i]).toBeLessThan(peak/2);
  expect(Math.min(...water.depth)).toBeGreaterThanOrEqual(0);
});

import { InundationDamage } from '../src/playground/inundationDamage';
it('keeps dry zones intact and preserves the release after a strong surge recedes', () => {
  for (const amplitude of [.65,4]) {
    const water=coastalWave(amplitude), damage=new InundationDamage(), i=shoreStation/water.dx;
    for(let t=.2;t<=150;t+=.2) {
      water.advance(.2);
      damage.advance(0,water.depth[i],water.discharge[i],t,.2);
    }
    expect(damage.count>0).toBe(amplitude===4);
    expect(damage.releases.slice(48).every(v=>v===1e6)).toBe(true);
  }
});
