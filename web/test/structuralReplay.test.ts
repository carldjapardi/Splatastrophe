import { Entity, Vec3 } from 'playcanvas';
import { describe, expect, it } from 'vitest';
import catalog from '../public/catalog.json';
import { parseCatalog } from '../src/playground/catalog';
import { alignReplay, applyMotion, decodeMotion } from '../src/playground/structuralReplay';
import type { ReplayCase } from '../src/playground/structuralReplay';

const scenario: ReplayCase = {
  id: 'overload', title: '3.2 g', file: 'overload.bin', fps: 16, frames: 2, stepMeters: .0025, pgaG: 3.2, markers: [],
};

describe('Clock Tower structural replay', () => {
  it('opts in only the Clock Tower and accepts only versioned local replay manifests', () => {
    const landmarks = parseCatalog(catalog).filter(entry => entry.fixture === 'static-sog');
    expect(landmarks.filter(entry => entry.structuralReplay).map(entry => entry.id)).toEqual(['montreal-clock-tower']);
    const clock = catalog.buildings.find(entry => entry.id === 'montreal-clock-tower')!;
    const invalid = { ...clock, structuralReplay: 'models/replays/../manifest.json' };
    expect(() => parseCatalog({ schemaVersion: 1, buildings: [invalid] })).toThrow('Invalid local structural replay path');
  });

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
