import { Entity, Vec3 } from 'playcanvas';
import { describe, expect, it } from 'vitest';
import { alignReplay, applyMotion, decodeMotion } from '../src/playground/structuralReplay';
import type { ReplayCase } from '../src/playground/structuralReplay';

const scenario: ReplayCase = {
  id: 'mw8', title: 'Mw 8', file: 'mw8.bin', fps: 16, frames: 2, stepMeters: .0025, pgaG: .266, markers: [],
};

describe('Clock Tower structural replay', () => {
  it('restores world alignment with the catalog basis from physical meters', () => {
    const entity = new Entity();
    alignReplay(entity, { originInMeters: [2, -3], yawRadians: Math.PI / 2, heightMeters: 45 });
    const point = entity.getWorldTransform().transformPoint(new Vec3(4, 5, 45));
    expect(point.x).toBeCloseTo(-2 / 45);
    expect(point.y).toBeCloseTo(6 / 45);
    expect(point.z).toBeCloseTo(1);
  });

  it('decodes signed frame offsets without modifying the rest positions', () => {
    const bytes = new ArrayBuffer(24);
    new Float32Array(bytes, 0, 3).set([1, 2, 45]);
    new Int16Array(bytes, 12).set([0, 0, 0, 10, -10, -16000]);
    const track = decodeMotion(bytes, 1, scenario);
    const result = new Float32Array(3);
    applyMotion(track, 1, result);
    expect(result[0]).toBeCloseTo(1.025);
    expect(result[1]).toBeCloseTo(1.975);
    expect(result[2]).toBe(5);
    applyMotion(track, 0, result);
    expect(Array.from(result)).toEqual([1, 2, 45]);
    expect(() => decodeMotion(bytes.slice(0, 23), 1, scenario)).toThrow('Invalid replay motion size');
  });
});
