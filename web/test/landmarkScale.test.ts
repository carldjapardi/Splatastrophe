import {expect, it} from 'vitest';
import catalog from '../public/catalog.json';
import {landmarkMetersPerUnit, landmarkRealHeight} from '../src/playground/landmarkScale';

it('gives every splat landmark on the site a real size for the tsunami', () => {
  const landmarks = catalog.buildings.filter(b => b.fixture === 'static-sog');
  const unsized = landmarks.filter(b => !(b.id in landmarkRealHeight) && (b as {physics?: {kind: string}}).physics?.kind !== 'structural-parts');
  expect(unsized.map(b => b.id)).toEqual([]);
});

it('converts a splat height to metres per scene unit', () => {
  expect(landmarkMetersPerUnit('michelangelo-david', .5)).toBeCloseTo(10.34);
  expect(landmarkMetersPerUnit('unknown', 1)).toBeUndefined();
  expect(landmarkMetersPerUnit('michelangelo-david', 0)).toBeUndefined();
});
