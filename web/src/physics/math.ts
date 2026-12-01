import type { Quat, Vec3 } from './types';

export function vec(value: Vec3): { x: number; y: number; z: number } {
  return { x: value[0], y: value[1], z: value[2] };
}

export function rotate(q: Quat, v: Vec3): [number, number, number] {
  const t = [
    2 * (q[1] * v[2] - q[2] * v[1]),
    2 * (q[2] * v[0] - q[0] * v[2]),
    2 * (q[0] * v[1] - q[1] * v[0]),
  ] as const;
  return [
    v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]),
    v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]),
    v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0]),
  ];
}

export function transformPoint(
  position: Vec3,
  rotation: Quat,
  local: Vec3,
): [number, number, number] {
  const [x, y, z] = rotate(rotation, local);
  return [position[0] + x, position[1] + y, position[2] + z];
}

/** Smallest angle between two orientations, radians. */
export function relativeAngle(a: Quat, b: Quat): number {
  const dot = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return 2 * Math.acos(Math.min(1, dot));
}

export function hypot3(x: number, y: number, z: number): number {
  return Math.hypot(x, y, z);
}
