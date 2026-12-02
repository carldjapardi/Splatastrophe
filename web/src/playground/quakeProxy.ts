// A dimensionless, educational cantilever with a square section one height wide.
// Every landmark displays this same proxy. Material and geometry are assumed.
import { underSiteQuake } from './underSiteQuake';

// BSSA14 median PGA in g, global strike-slip scenario, Rjb 15 km, Vs30 760 m/s (Mw 4 to 8 in 0.25 steps).
const pgaCurve = [0.006414, 0.010108, 0.016031, 0.025585, 0.041092, 0.066416, 0.108027, 0.118236, 0.129409, 0.141639, 0.155023, 0.169673, 0.185708, 0.203257, 0.222465, 0.243488, 0.266498];
/** Highest magnitude the playground accepts. Mw 10 is hypothetical: no fault on Earth is long enough. */
export const maxMagnitude = 10;
/** Above Mw 8 the PGA is extrapolated with the Mw 7.75 to 8 log slope (about x1.44 per unit). */
const extrapolationSlope = 4 * Math.log(pgaCurve[16] / pgaCurve[15]);
const m8Strength = pgaCurve[16] / pgaCurve[10];
const baseWindow = 3.4, tail = 1.4;
let magnitude = 6.5;
let underSitePga: number | undefined;
let underSiteDriveScale = 1;

export const quakeSupportStep = 1 / 120;
export const quakeGravityPerHeight = 2.2;

export function isUnderSiteStrength(strength: number) {
  return underSitePga !== undefined && strength === underSitePga / pgaCurve[10];
}

/**
 * Magnitude units above Mw 8. The active under-site run uses its slider magnitude
 * directly because its PGA uses separate stress-test targets above Mw 8.5.
 * Explicit reference strengths continue to use the legacy calibration.
 */
export function magnitudeExcess(strength: number) {
  if (isUnderSiteStrength(strength)) {
    return Math.max(0, magnitude - 8);
  }
  return strength > m8Strength ? Math.min(2, Math.log(strength / m8Strength) / extrapolationSlope) : 0;
}
/** Strong-shaking window: grows with rupture length above Mw 8 (3.4 s, M9 5.4 s, M10 7.5 s). */
export function shakingWindow(strength: number) { return baseWindow * (1 + 0.6 * magnitudeExcess(strength)); }
export function quakeDurationFor(strength: number) { return shakingWindow(strength) + tail; }
/** Playback length for the current magnitude (live binding; 4.8 s up to Mw 8). */
export let quakeDuration = quakeDurationFor(1);
export const grid = { x: 12, y: 6, z: 7 };
const frequency = 2.25, damping = .05, strainLimit = .012;
const omega = 2 * Math.PI * frequency;

function groundShape(time: number, excess: number): [number, number] {
  const window = baseWindow * (1 + 0.6 * excess);
  if (time <= 0 || time >= window) return [0, 0];
  const envelope = Math.sin(Math.PI * time / window) ** 2;
  // Great earthquakes add long-period (0.7 to 1.1 Hz) ground displacement on top of the
  // high-frequency shaking; zero at or below Mw 8 so the calibrated range is unchanged.
  return [
    envelope * (.005 * Math.sin(14 * time) + .0015 * Math.sin(23 * time) + .006 * excess * Math.sin(4.4 * time)),
    envelope * (.0028 * Math.sin(16 * time) + .004 * excess * Math.sin(6.9 * time + .7)),
  ];
}

function supportAcceleration(time: number, excess: number): [number, number] {
  const dt = quakeSupportStep;
  const a = groundShape(time - dt, excess), b = groundShape(time, excess), c = groundShape(time + dt, excess);
  return [(a[0] - 2 * b[0] + c[0]) / dt ** 2, (a[1] - 2 * b[1] + c[1]) / dt ** 2];
}

function peakSupportAcceleration(excess: number) {
  const steps = Math.ceil(baseWindow * (1 + .6 * excess) / quakeSupportStep);
  let peak = 0;
  for (let i = 0; i <= steps; i++) peak = Math.max(peak, Math.hypot(...supportAcceleration(i * quakeSupportStep, excess)));
  return peak;
}

export function ground(time: number, strength: number): [number, number] {
  const [x, y] = groundShape(time, magnitudeExcess(strength));
  const scale = isUnderSiteStrength(strength) ? underSiteDriveScale : strength;
  return [x * scale, y * scale];
}

/** Horizontal acceleration expressed as multiples of the simulation's gravity. */
export function underSiteAccelerationG(time: number, strength: number): [number, number] | null {
  if (!isUnderSiteStrength(strength)) return null;
  const [x, y] = supportAcceleration(time, magnitudeExcess(strength));
  const scale = underSiteDriveScale / quakeGravityPerHeight;
  return [x * scale, y * scale];
}

export function fiberStrain(x: number, y: number, z: number, ux: number, uy: number) {
  // u/H = q (3z² - z³)/2, axial strain = -distance from neutral axis × curvature.
  return Math.max(0, -1.5 * (1 - z) * (x * ux + y * uy));
}

export function simulateProxy(strength = 1, hz = 240) {
  const dt = 1 / hz;
  const frames = Array.from({length: Math.ceil(quakeDurationFor(strength) * hz) + 1}, () => [0, 0, 0, 0]);
  const release = new Float32Array(grid.x * grid.y * grid.z).fill(Infinity);
  const supportLost = new Uint8Array(release.length);
  let ux = 0, uy = 0, vx = 0, vy = 0;
  let prev = ground(-dt, strength), here = ground(0, strength);
  for (let i = 0; i < frames.length; i++) {
    const t = i * dt;
    frames[i] = [here[0], here[1], ux, uy];
    for (let z = 0; z < grid.z; z++) {
      const level = (z + .5) / grid.z;
      for (let y = 0; y < grid.y; y++) {
        for (let x = 0; x < grid.x; x++) {
          const id = (z * grid.y + y) * grid.x + x;
          if (release[id] <= t) continue;
          const strain = fiberStrain(2*(x+.5)/grid.x-1, 2*(y+.5)/grid.y-1, level, ux, uy);
          if (strain >= strainLimit) release[id] = t;
          else if (z && t >= release[id-grid.x*grid.y] + .12) {
            release[id] = t;
            supportLost[id] = 1;
          }
        }
      }
    }
    const next = ground(t + dt, strength);
    const agx = (next[0] - 2*here[0] + prev[0]) / (dt*dt);
    const agy = (next[1] - 2*here[1] + prev[1]) / (dt*dt);
    vx += dt * (-agx - 2*damping*omega*vx - omega*omega*ux);
    vy += dt * (-agy - 2*damping*omega*vy - omega*omega*uy);
    ux += vx*dt; uy += vy*dt;
    prev = here; here = next;
  }
  return { frames, release, supportLost, hz, strainLimit, firstBreak: Math.min(...release) };
}

let reference: ReturnType<typeof simulateProxy> | undefined;
export function setMagnitude(value: number, site: 'reference' | 'under-site' = 'reference') {
  magnitude = Number.isFinite(value) ? Math.max(4,Math.min(maxMagnitude,value)) : 6.5;
  underSitePga = site === 'under-site' ? underSiteQuake(magnitude).pga : undefined;
  if (underSitePga !== undefined) {
    underSiteDriveScale = underSitePga * quakeGravityPerHeight / peakSupportAcceleration(Math.max(0, magnitude - 8));
  }
  reference = undefined;
  quakeDuration = quakeDurationFor(scenarioPga()/pgaCurve[10]);
}
export function currentMagnitude() { return magnitude; }
export function scenarioPga() {
  if (underSitePga !== undefined) return underSitePga;
  if (magnitude > 8) return pgaCurve[16]*Math.exp(extrapolationSlope*(magnitude-8));
  const i = (magnitude-4)*4, lo = Math.floor(i), hi = Math.min(lo+1,pgaCurve.length-1);
  return pgaCurve[lo]+(pgaCurve[hi]-pgaCurve[lo])*(i-lo);
}
export function proxyScenario() { return reference ??= simulateProxy(scenarioPga()/pgaCurve[10]); }

export function proxyCell(x: number, y: number, z: number) {
  const index = (u: number, n: number) => Math.max(0, Math.min(n-1, Math.floor(u*n)));
  return (index(z,grid.z)*grid.y+index(.5+.5*y,grid.y))*grid.x+index(.5+.5*x,grid.x);
}
