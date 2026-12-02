export interface FloodSurface {
  position: readonly number[];
  half: readonly number[];
  wet: number;
  velocity: number;
}

export class FloodExposure {
  private readonly incoming = new Float64Array(96 * 48);
  private readonly outgoing = new Float64Array(96 * 48);

  compute(surfaces: readonly FloodSurface[]): number[] {
    if (!surfaces.length) return [];
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const {position: p, half: h, wet} of surfaces) {
      minX = Math.min(minX, p[0] - h[0]); maxX = Math.max(maxX, p[0] + h[0]);
      minZ = Math.min(minZ, p[2] - h[2]); maxZ = Math.max(maxZ, p[2] - h[2] + 2 * h[2] * wet);
    }
    const dx = Math.max(maxX - minX, 1e-9) / 96, dz = Math.max(maxZ - minZ, 1e-9) / 48;
    const ranges = surfaces.map(({position: p, half: h, wet}) => [
      Math.max(0, Math.floor((p[0] - h[0] - minX) / dx)), Math.min(95, Math.ceil((p[0] + h[0] - minX) / dx) - 1),
      Math.max(0, Math.floor((p[2] - h[2] - minZ) / dz)), Math.min(47, Math.ceil((p[2] - h[2] + 2 * h[2] * wet - minZ) / dz) - 1),
    ]);
    this.incoming.fill(Infinity);
    this.outgoing.fill(-Infinity);
    surfaces.forEach(({position: p, half: h}, i) => {
      const [x0, x1, z0, z1] = ranges[i];
      for (let z = z0; z <= z1; z++) for (let x = x0; x <= x1; x++) {
        const k = z * 96 + x;
        this.incoming[k] = Math.min(this.incoming[k], p[1] - h[1]);
        this.outgoing[k] = Math.max(this.outgoing[k], p[1] + h[1]);
      }
    });
    return surfaces.map(({position: p, half: h, velocity}, i) => {
      const [x0, x1, z0, z1] = ranges[i];
      let count = 0, exposed = 0;
      for (let z = z0; z <= z1; z++) for (let x = x0; x <= x1; x++) {
        const k = z * 96 + x;
        count++;
        if (velocity >= 0 ? p[1] - h[1] <= this.incoming[k] + 1e-8 : p[1] + h[1] >= this.outgoing[k] - 1e-8) exposed++;
      }
      return count ? exposed / count : 0;
    });
  }
}
