// Conservative 1-D shallow-water fluxes with hydrostatic reconstruction at bed steps.
export const gravity = 9.81;

export class ShallowWater {
  readonly depth: Float64Array;
  readonly discharge: Float64Array;
  private readonly dh: Float64Array;
  private readonly dq: Float64Array;

  constructor(readonly bed: Float64Array, readonly dx: number, readonly manning = 0) {
    this.depth = bed.map(z => Math.max(0, -z));
    this.discharge = new Float64Array(bed.length);
    this.dh = new Float64Array(bed.length);
    this.dq = new Float64Array(bed.length);
  }

  advance(seconds: number) {
    const { bed, depth: h, discharge: q, dh, dq } = this;
    while (seconds > 1e-9) {
      let speed = 0;
      for (let i = 0; i < h.length; i++) {
        if (h[i] > 1e-6) speed = Math.max(speed, Math.abs(q[i] / h[i]) + Math.sqrt(gravity * h[i]));
      }
      const dt = Math.min(seconds, 0.38 * this.dx / Math.max(speed, 0.001));
      dh.fill(0);
      dq.fill(0);
      for (let edge = 0; edge <= h.length; edge++) {
        const left = Math.max(0, edge - 1), right = Math.min(h.length - 1, edge);
        const top = Math.max(bed[left], bed[right]);
        const hl = Math.max(0, h[left] + bed[left] - top);
        const hr = Math.max(0, h[right] + bed[right] - top);
        const ul = h[left] > 1e-6 ? q[left] / h[left] : 0;
        const ur = h[right] > 1e-6 ? q[right] / h[right] : 0;
        const ql = hl * ul, qr = hr * ur;
        const a = Math.max(Math.abs(ul) + Math.sqrt(gravity*hl), Math.abs(ur) + Math.sqrt(gravity*hr));
        const mass = 0.5 * (ql + qr - a*(hr-hl));
        const momentum = 0.5 * (ql*ul + qr*ur + 0.5*gravity*(hl*hl + hr*hr) - a*(qr-ql));
        if (edge > 0) {
          dh[left] -= mass;
          dq[left] -= momentum + 0.5*gravity*(h[left]**2 - hl**2);
        }
        if (edge < h.length) {
          dh[right] += mass;
          dq[right] += momentum + 0.5*gravity*(h[right]**2 - hr**2);
        }
      }
      for (let i = 0; i < h.length; i++) {
        h[i] = Math.max(0, h[i] + dt/this.dx * dh[i]);
        q[i] = h[i] > 1e-6 ? q[i] + dt/this.dx*dq[i] : 0;
        if (this.manning > 0 && h[i] > 1e-6) q[i] /= 1 + dt * gravity * this.manning ** 2 * Math.abs(q[i]) / h[i] ** (7 / 3);
      }
      seconds -= dt;
    }
  }
}

export const shoreStation = 270;
export function coastalWave(amplitude = 1.3) {
  const dx = 2;
  const bed = Float64Array.from({ length: 513 }, (_, i) => -4 + Math.max(0, i*dx - 100)*0.026);
  const wave = new ShallowWater(bed, dx, .025);
  for (let i = 0; i < bed.length; i++) {
    const still = wave.depth[i];
    if (!still) continue;
    const rise = amplitude * Math.exp(-0.5*((i*dx - 58)/21)**2);
    wave.depth[i] += rise;
    wave.discharge[i] = wave.depth[i] * 2*(Math.sqrt(gravity*wave.depth[i]) - Math.sqrt(gravity*still));
  }
  return wave;
}
