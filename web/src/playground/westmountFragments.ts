import { FILTER_NEAREST, PIXELFORMAT_RGBA32F, PIXELFORMAT_RGBA8, Texture } from 'playcanvas';
import type { GraphicsDevice, GSplatComponent } from 'playcanvas';
import type { LandmarkMotionSpec } from './catalog';
import { proxyCell, proxyScenario } from './quakeProxy';
import fragmentUrl from './westmountFragments.wfr?url';

export async function loadWestmountFragments(
  device: GraphicsDevice, splats: GSplatComponent, source: Blob, spec: LandmarkMotionSpec,
  height: number, signal: AbortSignal,
) {
  const response = await fetch(fragmentUrl, { signal });
  if (!response.ok || !response.body) throw new Error('Unable to load Westmount fracture groups');
  const buffer = await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  signal.throwIfAborted();
  const header = new DataView(buffer);
  const count = header.getUint32(4, true), pieces = header.getUint32(8, true);
  const labelsOffset = 44 + pieces * 48;
  if (header.getUint32(0) !== 0x57465232 || !pieces || !count || buffer.byteLength !== labelsOffset + count*4) {
    throw new Error('Invalid Westmount fracture groups');
  }
  // A different packing order would attach splats to unrelated pieces.
  if (crypto.subtle) {
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', await source.arrayBuffer()));
    if (!digest.every((byte, i) => byte === header.getUint8(12+i))) throw new Error('Westmount surface version changed');
  }
  signal.throwIfAborted();
  const records = new Float32Array(buffer, 44, pieces * 12);
  const geometry = new Float32Array(pieces * 8);
  const model = proxyScenario();
  const lowerFirst = Array.from({length: pieces}, (_, id) => id)
    .sort((a, b) => records[12*a+2] - records[12*b+2]);
  // Each stored contact is lower than its parent, so this pass resolves the
  // entire support chain once, before playback.
  for (const id of lowerFirst) {
    const src = 12*id, dst = 8*id;
    geometry.set(records.subarray(src, src+8), dst);
    const cell = proxyCell((records[src]-spec.base[0])/spec.halfWidth,
      (records[src+1]-spec.base[1])/spec.halfDepth, (records[src+2]-spec.base[2])/height);
    let release = model.release[cell], supportLost = model.supportLost[cell];
    const contacts: number[] = [];
    for (let i=8; i<12; i++) {
      const below = records[src+i];
      if (below >= 0) contacts.push(geometry[8*below+3]);
    }
    // Visual support rule: release after half the sampled bearings have failed.
    contacts.sort((a,b) => a-b);
    const bearingLoss = contacts[Math.ceil(contacts.length / 2)-1] ?? Infinity;
    if (bearingLoss + .09 < release) {
      release = bearingLoss + .09;
      supportLost = 1;
    }
    geometry[dst+3] = release;
    geometry[dst+7] = supportLost;
  }
  const ids = new Uint16Array(buffer, labelsOffset, count * 2);
  const make = (name: string, width: number, height: number, format: number) =>
    new Texture(device, {name, width, height, format, mipmaps:false, minFilter:FILTER_NEAREST, magFilter:FILTER_NEAREST});
  const membership = make('Westmount splat memberships', 1024, Math.ceil(count/1024), PIXELFORMAT_RGBA8);
  (membership.lock() as Uint8Array).set(new Uint8Array(buffer,labelsOffset));
  membership.unlock();
  const shape = make('Westmount fragment pivots and extents', 256, Math.ceil(pieces/128), PIXELFORMAT_RGBA32F);
  (shape.lock() as Float32Array).set(geometry);
  shape.unlock();
  splats.setParameter('uRubbleIds', membership);
  splats.setParameter('uRubbleShapes', shape);
  return {
    releaseForSplat(index: number) {
      const start = ids[index*2]*8;
      return {time: geometry[start+3], supportLost: !!geometry[start+7]};
    },
    dispose() { membership.destroy(); shape.destroy(); },
  };
}
