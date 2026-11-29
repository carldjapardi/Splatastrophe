// A dimensionless, educational cantilever with a square section one height wide.
// Every landmark displays this same proxy. Material and geometry are assumed.
export const quakeDuration = 4.8;
export const grid = { x: 12, y: 6, z: 7 };
const frequency = 2.25, damping = .05, strainLimit = .012;
const omega = 2 * Math.PI * frequency;

export function ground(time: number, strength: number) {
  const envelope = time > 0 && time < 3.4 ? Math.sin(Math.PI * time / 3.4) ** 2 : 0;
  return [
    strength * envelope * (.005 * Math.sin(14 * time) + .0015 * Math.sin(23 * time)),
    strength * envelope * .0028 * Math.sin(16 * time),
  ];
}

export function fiberStrain(x: number, y: number, z: number, ux: number, uy: number) {
  // u/H = q (3z² - z³)/2, axial strain = -distance from neutral axis × curvature.
  return Math.max(0, -1.5 * (1 - z) * (x * ux + y * uy));
}

export function simulateProxy(strength = 1, hz = 240) {
  const dt = 1 / hz;
  const frames = Array.from({length: Math.ceil(quakeDuration * hz) + 1}, () => [0, 0, 0, 0]);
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
// BSSA14 median PGA in g, global strike-slip scenario, Rjb 15 km, Vs30 760 m/s.
const pgaCurve = [0.006414, 0.010108, 0.016031, 0.025585, 0.041092, 0.066416, 0.108027, 0.118236, 0.129409, 0.141639, 0.155023, 0.169673, 0.185708, 0.203257, 0.222465, 0.243488, 0.266498];
let magnitude = 6.5;
export function setMagnitude(value: number) {
  magnitude = Number.isFinite(value) ? Math.max(4,Math.min(8,value)) : 6.5;
  reference = undefined;
}
export function scenarioPga() {
  const i = (magnitude-4)*4, lo = Math.floor(i), hi = Math.min(lo+1,pgaCurve.length-1);
  return pgaCurve[lo]+(pgaCurve[hi]-pgaCurve[lo])*(i-lo);
}
export function proxyScenario() { return reference ??= simulateProxy(scenarioPga()/pgaCurve[10]); }

export function proxyCell(x: number, y: number, z: number) {
  const index = (u: number, n: number) => Math.max(0, Math.min(n-1, Math.floor(u*n)));
  return (index(z,grid.z)*grid.y+index(.5+.5*y,grid.y))*grid.x+index(.5+.5*x,grid.x);
}
