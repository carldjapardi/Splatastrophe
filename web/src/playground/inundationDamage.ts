// Illustrative movable facade fragments on an idealized coast. The transect supplies
// depth and velocity at each group's position. Thresholds are generic scenario assumptions.
export const exposureRows = 16;
export const heightBands = 12;
export const resistanceBands = 4;
export const bandHeight = .45;
export class InundationDamage {
  readonly releases = new Float32Array(exposureRows*heightBands*resistanceBands).fill(1e6);
  readonly exposure = new Float32Array(this.releases.length);
  changed = false;
  count = 0;

  advance(row: number, depth: number, discharge: number, time: number, dt: number) {
    const speed = depth > .05 ? discharge/depth : 0;
    for (let band=0; band<heightBands; band++) {
      const wet = Math.max(0,depth-(band+.5)*bandHeight);
      // Integrated hydrostatic + drag force per metre of wetted face, kN/m.
      const force = 4.905*wet*wet + .75*wet*speed*speed;
      for (let strength=0; strength<resistanceBands; strength++) {
        const i = (row*heightBands+band)*resistanceBands+strength;
        if (this.releases[i] < 1e6) continue;
        const threshold = 3.5 + 3.2*strength;
        this.exposure[i] = force>threshold ? this.exposure[i]+dt*(force/threshold-1) : 0;
        if (this.exposure[i] >= .65) {
          this.releases[i] = time;
          this.count++;
          this.changed = true;
        }
      }
    }
  }
}
