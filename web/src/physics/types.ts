/** Shared rigid-body / joint types. Landmark earthquakes and later part
 * decompositions (e.g. Yushan's Gate work) can both feed this layer. */

export type Vec3 = readonly [number, number, number];
export type Quat = readonly [number, number, number, number];

export const GROUND_ID = '__ground__';

export interface AssemblyBodySpec {
  id: string;
  halfExtents: Vec3;
  position: Vec3;
  /** Overrides `AssemblySpec.density` (e.g. a hollow tower course vs. heavy bells). */
  density?: number;
  /** Start as a kinematic body (e.g. a buried sand clump) until activated. */
  kinematic?: boolean;
}

export interface AssemblyJointSpec {
  id: string;
  /** `GROUND_ID` attaches this body to the kinematic ground. */
  bodyA: string;
  bodyB: string;
  /** Joint anchor in body A's local space, meters. */
  anchorA: Vec3;
  /** Joint anchor in body B's local space, meters. */
  anchorB: Vec3;
  /** Break when world-space anchor separation exceeds this many meters. */
  breakSeparation: number;
  /** Break when the relative rotation exceeds this many radians. */
  breakAngle: number;
  /** Used once the joint yields into a plastic hinge (ductile steel). Defaults to `breakAngle`. */
  hingeBreakAngle?: number;
}

export interface AssemblySpec {
  gravity: Vec3;
  density: number;
  friction: number;
  restitution: number;
  linearDamping: number;
  angularDamping: number;
  fixedTimestep: number;
  /** Idle bodies may sleep. Default false, so earthquake chunks stay awake. */
  canSleep?: boolean;
  /** Continuous collision detection. Default true. Disable for large clump counts. */
  ccd?: boolean;
  /** Rapier constraint solver iterations. Default 4. Lower is cheaper. */
  solverIterations?: number;
  /** Used while the ground is being driven, e.g. a quake. */
  movingSolverIterations?: number;
  /** Half-extents of the ground box. Its top face sits at z = 0. */
  groundHalfExtents: Vec3;
  bodies: AssemblyBodySpec[];
  joints: AssemblyJointSpec[];
}

export interface BodyState {
  id: string;
  position: [number, number, number];
  rotation: [number, number, number, number];
}

export interface JointState {
  id: string;
  bodyA: string;
  bodyB: string;
  intact: boolean;
  separation: number;
  angle: number;
  breakSeparation: number;
  breakAngle: number;
  /** True once a ductile joint has yielded into a plastic hinge. */
  hinged?: boolean;
}
