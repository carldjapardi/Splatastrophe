import { describe, expect, it } from 'vitest';
import { tohokuHorizontalPeakG, underSiteQuake } from '../src/playground/underSiteQuake';
import { ground, quakeDuration, quakeGravityPerHeight, quakeSupportStep, scenarioPga, setMagnitude, underSiteAccelerationG } from '../src/playground/quakeProxy';

describe('reference-rock PGA above a strike-slip rupture', () => {
  it.each([[4, .032539], [5, .164140], [5.5, .382893], [6.5, .432632], [7, .459874], [8.5, .552332]])(
    'reproduces the BSSA14 value at Mw %s', (magnitude, pga) => {
      expect(underSiteQuake(magnitude).pga).toBeCloseTo(pga, 6);
      expect(underSiteQuake(magnitude).stressTest).toBe(false);
    },
  );

  it('separates the published magnitude range from the synthetic targets', () => {
    expect(underSiteQuake(9)).toEqual({ pga: tohokuHorizontalPeakG, stressTest: true });
    expect(underSiteQuake(10)).toEqual({ pga: 3, stressTest: true });
    expect(underSiteQuake(8.75).pga).toBeCloseTo((underSiteQuake(8.5).pga + tohokuHorizontalPeakG) / 2, 8);
    expect(underSiteQuake(9.5).pga).toBeCloseTo((tohokuHorizontalPeakG + 3) / 2, 8);
  });

  it.each([6.5, 8.5, 9, 10])('applies the target acceleration at Mw %s on the solver timestep', (magnitude) => {
    try {
      setMagnitude(magnitude, 'under-site');
      const target = scenarioPga(), strength = target / .155023, dt = quakeSupportStep;
      let peakG = 0;
      for (let frame = 0; frame <= Math.ceil(quakeDuration / dt); frame++) {
        const at = frame * dt;
        const before = ground(at - dt, strength), current = ground(at, strength), after = ground(at + dt, strength);
        const x = (before[0] - 2 * current[0] + after[0]) / (dt ** 2 * quakeGravityPerHeight);
        const y = (before[1] - 2 * current[1] + after[1]) / (dt ** 2 * quakeGravityPerHeight);
        peakG = Math.max(peakG, Math.hypot(x, y));
        expect(underSiteAccelerationG(at, strength)?.[0]).toBeCloseTo(x, 9);
        expect(underSiteAccelerationG(at, strength)?.[1]).toBeCloseTo(y, 9);
      }
      expect(peakG).toBeCloseTo(target, 8);
      expect(ground(quakeDuration, strength)).toEqual([0, 0]);
    } finally {
      setMagnitude(6.5);
    }
    expect(scenarioPga()).toBeCloseTo(.155023, 6);
  });
});
