import { gravity } from './shallowWater';
import type { ShallowWater } from './shallowWater';

const clamp01 = (value: number) => Math.min(1, Math.max(0, value));

export class CoastalFoam {
  readonly coverage: Float32Array;
  readonly breaking: Float32Array;
  private readonly previous: Float32Array;
  private readonly velocity: Float32Array;

  constructor(length: number) {
    this.coverage = new Float32Array(length);
    this.breaking = new Float32Array(length);
    this.previous = new Float32Array(length);
    this.velocity = new Float32Array(length);
  }

  advance(water: ShallowWater, seconds: number) {
    const { depth, discharge, bed, dx } = water;
    const last = depth.length - 1;
    const decay = Math.exp(-seconds / 6);
    this.previous.set(this.coverage);
    for (let i = 0; i <= last; i++) this.velocity[i] = depth[i] > .025 ? discharge[i] / depth[i] : 0;

    for (let i = 0; i <= last; i++) {
      const left = Math.max(0, i - 1), right = Math.min(last, i + 1);
      const h = depth[i], speed = this.velocity[i];
      if (h <= .018) {
        this.coverage[i] = this.breaking[i] = 0;
        continue;
      }
      const width = Math.max(1, right - left) * dx;
      const crestSlope = Math.abs(bed[left] + depth[left] - bed[right] - depth[right]) / width;
      const convergence = Math.max(0, this.velocity[left] - this.velocity[right]) / width;
      const froude = Math.abs(speed) / Math.sqrt(gravity * h);
      // An artistic aeration source from a steep, compressing or fast-moving bore.
      const source = clamp01(((crestSlope - .035) * 7 + Math.max(0, convergence - .03) * 1.4) * (1 + .25 * Math.max(0, froude - 1)))
        * clamp01(Math.abs(speed) / .9);
      const upstream = Math.min(last, Math.max(0, i - speed * seconds / dx));
      const cell = Math.floor(upstream), fraction = upstream - cell;
      const carried = this.previous[cell] * (1 - fraction) + this.previous[Math.min(last, cell + 1)] * fraction;
      const remaining = carried * decay;
      this.breaking[i] = source;
      this.coverage[i] = 1 - (1 - remaining) * Math.exp(-1.65 * source * seconds);
    }
  }
}
