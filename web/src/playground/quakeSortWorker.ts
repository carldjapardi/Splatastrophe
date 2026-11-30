/**
 * Off-main-thread transform of quake sort centers (see quakeSortCenters.ts). The worker holds
 * the rest centers and per-splat chunk ids; each job sends only the per-chunk affines and gets
 * back a transferred Float32Array of moved centers. Spent arrays are handed back for reuse.
 */
import { fillMovedCenters } from './quakeSortCenters';

export type QuakeSortRequest =
  | { kind: 'init'; rest: Float32Array; chunkOf: Uint16Array }
  | { kind: 'job'; id: number; affine: Float64Array }
  | { kind: 'recycle'; buffer: ArrayBuffer };

export interface QuakeSortResult { id: number; centers: Float32Array; minMax: Float64Array }

export function createQuakeSortHandler(post: (result: QuakeSortResult, transfer: Transferable[]) => void) {
  let rest: Float32Array | null = null;
  let chunkOf: Uint16Array | null = null;
  const spare: ArrayBuffer[] = [];
  return (message: QuakeSortRequest) => {
    if (message.kind === 'init') { rest = message.rest; chunkOf = message.chunkOf; spare.length = 0; return; }
    if (message.kind === 'recycle') { if (rest && message.buffer.byteLength === rest.byteLength) spare.push(message.buffer); return; }
    if (!rest || !chunkOf) return;
    const buffer = spare.pop() ?? new ArrayBuffer(rest.byteLength);
    const centers = new Float32Array(buffer);
    const minMax = Float64Array.from([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
    fillMovedCenters(rest, chunkOf, message.affine, centers, 0, chunkOf.length, minMax);
    post({ id: message.id, centers, minMax }, [buffer]);
  };
}

declare const self: { onmessage: ((event: { data: QuakeSortRequest }) => void) | null; postMessage(m: unknown, t: Transferable[]): void } | undefined;
if (typeof self !== 'undefined' && typeof (globalThis as { WorkerGlobalScope?: unknown }).WorkerGlobalScope !== 'undefined') {
  const handle = createQuakeSortHandler((result, transfer) => self!.postMessage(result, transfer));
  self.onmessage = (event) => handle(event.data);
}
