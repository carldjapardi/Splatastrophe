/** BSSA14 (2014), global strike-slip PGA on reference rock (Vs30 = 760 m/s). */
const bssa14 = {
  strikeSlip: 0.4856,
  hingeMagnitude: 5.5,
  lowMagnitudeSlope: 1.431,
  lowMagnitudeCurvature: 0.05053,
  highMagnitudeSlope: -0.1662,
  pathSlope: -1.134,
  pathMagnitudeSlope: 0.1917,
  attenuation: -0.008088,
  pseudoDepthKm: 4.5,
  referenceMagnitude: 4.5,
};

export const maxGroundMotionMagnitude = 8.5;
export const tohokuHorizontalPeakG = 2699.8864 / 980.665;
export const extremeStressTestPeakG = 3;

export function underSiteQuake(magnitude: number) {
  const stressTest = magnitude > maxGroundMotionMagnitude;
  const input = Math.min(magnitude, maxGroundMotionMagnitude);
  const { strikeSlip, hingeMagnitude, lowMagnitudeSlope, lowMagnitudeCurvature,
    highMagnitudeSlope, pathSlope, pathMagnitudeSlope, attenuation, pseudoDepthKm, referenceMagnitude } = bssa14;
  const delta = input - hingeMagnitude;
  const source = strikeSlip + (delta <= 0
    ? lowMagnitudeSlope * delta + lowMagnitudeCurvature * delta * delta
    : highMagnitudeSlope * delta);
  // Rjb is the horizontal distance to the rupture projection. At Rjb=0 the
  // effective path distance is h. Both site response terms vanish at Vs30=760.
  const path = (pathSlope + pathMagnitudeSlope * (input - referenceMagnitude)) * Math.log(pseudoDepthKm)
    + attenuation * (pseudoDepthKm - 1);
  const median = Math.exp(source + path);
  if (!stressTest) return { pga: median, stressTest };
  // Explicit demonstration targets. NIED MYG004 supplies the published peak, not the waveform.
  const start = magnitude <= 9 ? median : tohokuHorizontalPeakG;
  const end = magnitude <= 9 ? tohokuHorizontalPeakG : extremeStressTestPeakG;
  const progress = magnitude <= 9 ? (magnitude - 8.5) / .5 : Math.min(1, magnitude - 9);
  return { pga: start + (end - start) * progress, stressTest };
}
