import { CoastalFoam } from './coastalFoam';
import { coastalWave, shoreStation } from './shallowWater';
import type { WaterColumn } from './floodPhysics';

export const coastalDuration = 150;
export const coastalPlaybackRate = 4;
/** Model seconds of approach shown before water first reaches the landmark (about 2 s on screen). */
export const coastalArrivalLead = 8;

/** Model seconds until water first wets the landmark's base (shore station). */
export function coastalArrivalTime(amplitude: number) {
  const water = coastalWave(amplitude);
  const at = shoreStation / water.dx;
  let time = 0;
  while (time < coastalDuration && water.depth[at] <= .025) { water.advance(.2); time += .2; }
  return time;
}

export function coastalScale(halfWidth: number, halfDepth: number, metersPerUnit?: number, bridge = false) {
  if (metersPerUnit !== undefined && Number.isFinite(metersPerUnit) && metersPerUnit > 0) return 1 / metersPerUnit;
  return bridge ? 1 / 2000 : 2 * Math.max(halfWidth, halfDepth, .001) / 45;
}

export function sampleTransect(water: { depth: ArrayLike<number>; discharge: ArrayLike<number>; dx: number }, scale: number, y: number): WaterColumn {
  const at = (shoreStation + y / scale) / water.dx;
  const n = water.depth.length;
  if (!Number.isFinite(at)) return { depth: 0, velocity: 0 };
  const i = Math.max(0, Math.min(n - 2, Math.floor(at)));
  const t = Math.max(0, Math.min(1, at - i));
  const depth = water.depth[i] + t * (water.depth[i + 1] - water.depth[i]);
  const discharge = water.discharge[i] + t * (water.discharge[i + 1] - water.discharge[i]);
  return { depth, velocity: depth > 0.045 ? discharge / depth : 0 };
}

export class CoastalRunup {
  readonly water;
  readonly foam;
  time = 0;
  peakDepth = 0;
  /** Model time playback starts at: a short, visible approach before the water arrives, for every surge size. */
  readonly start: number;

  constructor(amplitude: number, readonly scale: number) {
    this.water = coastalWave(amplitude);
    this.foam = new CoastalFoam(this.water.depth.length);
    this.start = Math.max(0, coastalArrivalTime(amplitude) - coastalArrivalLead);
    this.advance(this.start);
  }

  advance(seconds: number) {
    let remaining = Number.isFinite(seconds) ? Math.min(coastalDuration - this.time, Math.max(0, seconds)) : 0;
    while (remaining > 1e-9) {
      const dt = Math.min(.2, remaining);
      this.water.advance(dt);
      this.foam.advance(this.water, dt);
      this.time += dt;
      remaining -= dt;
      this.peakDepth = Math.max(this.peakDepth, this.water.depth[shoreStation / this.water.dx]);
    }
    if (coastalDuration - this.time < 1e-7) this.time = coastalDuration;
  }

  field(y: number): WaterColumn {
    const sample = sampleTransect(this.water, this.scale, y);
    if (sample.depth <= .015) return {depth: 0, velocity: 0};
    const at = Math.max(0, Math.min(this.water.bed.length - 1, (shoreStation + y / this.scale) / this.water.dx));
    const i = Math.floor(at), mix = at - i;
    const bed = this.water.bed[i] * (1 - mix) + this.water.bed[Math.min(i + 1, this.water.bed.length - 1)] * mix;
    return {depth: Math.max(0, bed + sample.depth - this.water.bed[shoreStation / this.water.dx]), velocity: sample.velocity};
  }

  sample() {
    const {depth, velocity} = this.field(0);
    return {time: this.time, depth, velocity, scale: this.scale, peakDepth: this.peakDepth,
      receding: this.peakDepth > .1 && depth < .85 * this.peakDepth};
  }
}
