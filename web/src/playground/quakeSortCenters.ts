/**
 * CPU copy of the earthquake shader's splat motion, for depth sorting.
 *
 * PlayCanvas (WebGL, unified gsplat renderer) sorts splats in a worker using the resource's
 * CPU `centers`. The quake moves splats only in the work-buffer modifier (modifySplatCenter),
 * so without this the sort keeps using rest positions and moved pieces draw in the wrong
 * front-to-back order. Here every splat is moved rigidly with its body (same transform as
 * the shader: center = base + pose + R * (local - pivot)), written into a second centers
 * array, and handed to the engine by bumping `resource.centersVersion`. The engine then
 * re-feeds the sort worker and re-sorts. Sand-grain scatter is approximated by the clump's
 * rigid pose.
 */
import type { ChunkPoseSim } from './quakeTexture';

export interface QuakeSortGeometry {
  /** Splat → pose-texture column (body id map, or grid cell → chunk). */
  chunkOf: Uint16Array;
  /** Number of pose columns referenced by `chunkOf`. */
  chunkCount: number;
}

/** Column-major 4x4 (PlayCanvas Mat4.data). */
type Mat = ArrayLike<number>;

export function transformPoint(m: Mat, x: number, y: number, z: number, out: number[] | Float32Array, o = 0) {
  out[o] = m[0] * x + m[4] * y + m[8] * z + m[12];
  out[o + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
  out[o + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
}

/** Inverse of an affine column-major 4x4. */
export function invertAffine(m: Mat): Float64Array {
  const a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  const s = Math.abs(det) > 1e-30 ? 1 / det : 0;
  const r = new Float64Array(16);
  r[0] = A * s; r[4] = -(b * i - c * h) * s; r[8] = (b * f - c * e) * s;
  r[1] = B * s; r[5] = (a * i - c * g) * s; r[9] = -(a * f - c * d) * s;
  r[2] = C * s; r[6] = -(a * h - b * g) * s; r[10] = (a * e - b * d) * s;
  r[12] = -(r[0] * m[12] + r[4] * m[13] + r[8] * m[14]);
  r[13] = -(r[1] * m[12] + r[5] * m[13] + r[9] * m[14]);
  r[14] = -(r[2] * m[12] + r[6] * m[13] + r[10] * m[14]);
  r[15] = 1;
  return r;
}

/** Per-splat pose column for body-id landmarks (sand clumps, structural parts). */
export function chunksFromIds(ids: Uint16Array, count: number, chunkCount: number): QuakeSortGeometry {
  const chunkOf = new Uint16Array(count);
  for (let i = 0; i < count; i++) {
    const id = i < ids.length ? ids[i] : 0;
    chunkOf[i] = id < chunkCount ? id : 0;
  }
  return { chunkOf, chunkCount };
}

/** Per-splat pose column for grid-chunk landmarks, mirroring quakeCell/quakeChunkId in the shader. */
export function chunksFromCells(
  rest: Float32Array, model: Mat, base: ArrayLike<number>, height: number,
  halfSpan: [number, number], cells: { x: number; y: number; z: number }, cellToChunk: Uint16Array, chunkCount: number,
): QuakeSortGeometry {
  const count = rest.length / 3;
  const chunkOf = new Uint16Array(count);
  const p = [0, 0, 0];
  const cellIndex = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor(v * n)));
  for (let i = 0; i < count; i++) {
    transformPoint(model, rest[3 * i], rest[3 * i + 1], rest[3 * i + 2], p);
    const lx = p[0] - base[0], ly = p[1] - base[1], lz = p[2] - base[2];
    if (!(lz > 0)) continue; // ground splats stay on chunk 0, like the shader
    const cx = cellIndex(0.5 + 0.5 * lx / halfSpan[0], cells.x);
    const cy = cellIndex(0.5 + 0.5 * ly / halfSpan[1], cells.y);
    const cz = cellIndex(lz / height, cells.z);
    const chunk = cellToChunk[(cz * cells.y + cy) * cells.x + cx] & 255; // the texture stores the low byte
    chunkOf[i] = chunk < chunkCount ? chunk : 0;
  }
  return { chunkOf, chunkCount };
}

/**
 * Moves splats [start, end): out = A[chunkOf[i]] * rest[i], A a 3x4 per-chunk affine
 * (rows of 3 linear + 3 translations at 9..11). Extends minMax = [minX, minY, minZ, maxX, maxY, maxZ].
 * Shared by the main-thread fallback and the sort worker.
 */
export function fillMovedCenters(
  rest: Float32Array, chunkOf: Uint16Array, a: Float64Array, out: Float32Array, start: number, end: number, minMax: Float64Array,
) {
  let x0 = minMax[0], y0 = minMax[1], z0 = minMax[2], x1 = minMax[3], y1 = minMax[4], z1 = minMax[5];
  for (let i = start; i < end; i++) {
    const o = 12 * chunkOf[i];
    const x = rest[3 * i], y = rest[3 * i + 1], z = rest[3 * i + 2];
    const nx = a[o] * x + a[o + 1] * y + a[o + 2] * z + a[o + 9];
    const ny = a[o + 3] * x + a[o + 4] * y + a[o + 5] * z + a[o + 10];
    const nz = a[o + 6] * x + a[o + 7] * y + a[o + 8] * z + a[o + 11];
    out[3 * i] = nx; out[3 * i + 1] = ny; out[3 * i + 2] = nz;
    if (nx < x0) x0 = nx; if (nx > x1) x1 = nx;
    if (ny < y0) y0 = ny; if (ny > y1) y1 = ny;
    if (nz < z0) z0 = nz; if (nz > z1) z1 = nz;
  }
  minMax[0] = x0; minMax[1] = y0; minMax[2] = z0; minMax[3] = x1; minMax[4] = y1; minMax[5] = z1;
}

export interface QuakeSortUpdater {
  /** Per-chunk 3x4 affines captured by the last successful begin(). */
  readonly snapshot: Float64Array;
  /**
   * Snapshots the body transforms. Returns false when no body moved more than the tolerance
   * since the last snapshot (nothing to re-sort).
   */
  begin(sim: ChunkPoseSim, force?: boolean): boolean;
  /** Writes moved centers for splats [start, end) from the last snapshot; extends min/max. */
  fill(out: Float32Array, start: number, end: number): void;
  readonly count: number;
  /**
   * Writes moved model-space centers into `out` when any body moved more than the tolerance
   * since the last write. Returns false (and leaves `out` alone) when nothing moved.
   */
  update(sim: ChunkPoseSim, out: Float32Array, force?: boolean): boolean;
  /** Model-space bounds of the last written centers. */
  readonly min: Float64Array;
  readonly max: Float64Array;
}

export function createQuakeSortUpdater(
  rest: Float32Array, geometry: QuakeSortGeometry, model: Mat, base: ArrayLike<number>, tolerance: number,
): QuakeSortUpdater {
  const n = rest.length / 3;
  const { chunkOf, chunkCount } = geometry;
  const inv = invertAffine(model);
  const L = [model[0], model[1], model[2], model[4], model[5], model[6], model[8], model[9], model[10]];
  const Mt = [model[12], model[13], model[14]];
  const affine = new Float64Array(chunkCount * 12);
  const last = new Float64Array(chunkCount * 12).fill(NaN);
  const min = new Float64Array(3), max = new Float64Array(3);
  // Rough lever arm for comparing rotations with translations.
  let reach = 0;
  for (let k = 0; k < 3; k++) {
    let lo = Infinity, hi = -Infinity;
    for (let i = k; i < rest.length; i += 3) { const v = rest[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
    if (Number.isFinite(hi - lo)) reach = Math.max(reach, hi - lo);
  }

  function chunkAffine(column: number, pivot: ArrayLike<number>, pos: ArrayLike<number>, q: ArrayLike<number>) {
    let [x, y, z, w] = [q[0], q[1], q[2], q[3]];
    const len = Math.hypot(x, y, z, w);
    if (!(len > 0.5)) { x = 0; y = 0; z = 0; w = 1; } else { x /= len; y /= len; z /= len; w /= len; }
    // World rotation R (row-major).
    const R = [
      1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ];
    // World map: p -> R p + t, t = base + pos - R (base + pivot).
    const bp = [base[0] + pivot[0], base[1] + pivot[1], base[2] + pivot[2]];
    const t = [0, 1, 2].map((r) => base[r] + pos[r] - (R[3 * r] * bp[0] + R[3 * r + 1] * bp[1] + R[3 * r + 2] * bp[2]));
    // Model map: x -> inv(R (M x + Mt) + t) = invL R ML x + invL (R Mt + t) + invT.
    const o = 12 * column;
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let k = 0; k < 3; k++) {
          // (R ML)[k][c] with ML[k][c] = L[3c + k] (column-major)
          const rml = R[3 * k] * L[3 * c] + R[3 * k + 1] * L[3 * c + 1] + R[3 * k + 2] * L[3 * c + 2];
          s += inv[4 * k + r] * rml; // invL[r][k]
        }
        affine[o + 3 * r + c] = s;
      }
      let s = inv[12 + r];
      for (let k = 0; k < 3; k++) {
        const v = R[3 * k] * Mt[0] + R[3 * k + 1] * Mt[1] + R[3 * k + 2] * Mt[2] + t[k];
        s += inv[4 * k + r] * v;
      }
      affine[o + 9 + r] = s;
    }
  }

  const snapshot = new Float64Array(chunkCount * 12);
  const minMax = new Float64Array(6);
  const updater: QuakeSortUpdater = {
    min, max, count: n, snapshot,
    begin(sim, force = false) {
      const poses = new Map(sim.poses().map((pose) => [pose.id, pose]));
      for (let c = 0; c < chunkCount; c++) chunkAffine(c, [0, 0, 0], [0, 0, 0], [0, 0, 0, 1]);
      for (const chunk of sim.layout.chunks) {
        if (chunk.index >= chunkCount) continue;
        const pose = poses.get(chunk.id);
        if (pose && pose.position.every(Number.isFinite)) chunkAffine(chunk.index, chunk.pivot, pose.position, pose.rotation);
        else chunkAffine(chunk.index, chunk.pivot, chunk.pivot, [0, 0, 0, 1]);
      }
      let moved = force;
      for (let c = 0; c < chunkCount && !moved; c++) {
        const o = 12 * c;
        let rot = 0, tr = 0;
        for (let k = 0; k < 9; k++) rot = Math.max(rot, Math.abs(affine[o + k] - last[o + k]));
        for (let k = 9; k < 12; k++) tr = Math.max(tr, Math.abs(affine[o + k] - last[o + k]));
        if (!(rot * reach + tr <= tolerance)) moved = true; // NaN (first call) counts as moved
      }
      if (!moved) return false;
      last.set(affine);
      snapshot.set(affine);
      min.fill(Infinity); max.fill(-Infinity);
      minMax.set([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
      return true;
    },
    fill(out, start, end) {
      fillMovedCenters(rest, chunkOf, snapshot, out, start, end, minMax);
      min[0] = minMax[0]; min[1] = minMax[1]; min[2] = minMax[2];
      max[0] = minMax[3]; max[1] = minMax[4]; max[2] = minMax[5];
    },
    update(sim, out, force = false) {
      if (!updater.begin(sim, force)) return false;
      updater.fill(out, 0, n);
      return true;
    },
  };
  return updater;
}

/**
 * Throttle: at most ~15 re-sorts/s, at least `costFactor` x the CPU the last one cost (so this
 * stays near 1/costFactor of the main thread), and slower for very large splat counts so the
 * engine's centers copy and the sort worker keep up.
 */
export function nextSortInterval(lastCostMs: number, splats: number, costFactor = 8) {
  return Math.max(1000 / 15, costFactor * lastCostMs, splats / 20_000);
}

/** Splats transformed per animation frame are capped by this budget (time-sliced fill). */
export const sortFillBudgetMs = 3;
