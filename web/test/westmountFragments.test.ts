import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { expect, it } from 'vitest';

it('binds every packed Westmount splat and impact chip to the correct surface and a single parent', () => {
  const surface = readFileSync(new URL('../public/models/westmount-city-hall.sog', import.meta.url));
  const data = gunzipSync(readFileSync(new URL('../src/playground/westmountFragments.wfr', import.meta.url)));
  const count = data.readUInt32LE(4), pieces = data.readUInt32LE(8);
  expect(data.toString('ascii', 0, 4)).toBe('WFR2');
  expect(data.subarray(12,44)).toEqual(createHash('sha256').update(surface).digest());
  const offset = 44 + 48*pieces;
  expect(data.length).toBe(offset + 4*count);
  const parentOf = new Int32Array(pieces).fill(-1);
  for (let i = offset; i < data.length; i+=4) {
    const parent = data.readUInt16LE(i), chip = data.readUInt16LE(i+2);
    if (chip >= pieces || parent >= pieces || (parentOf[chip] >= 0 && parentOf[chip] !== parent)) {
      throw new Error('Invalid or disconnected fragment membership');
    }
    parentOf[chip] = parent;
  }
  expect(parentOf.some((parent, id) => parent >= 0 && parent !== id)).toBe(true);
  for (let id=0; id<pieces; id++) {
    const record = 44 + id*48;
    for (let field=8; field<12; field++) {
      const below = data.readFloatLE(record + field*4);
      if (below >= 0) expect(data.readFloatLE(44+48*below+8)).toBeLessThan(data.readFloatLE(record+8));
    }
  }
});
