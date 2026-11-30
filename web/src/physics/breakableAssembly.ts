import { RAPIER, ensureRapier } from './rapier';
import { hypot3, relativeAngle, transformPoint, vec } from './math';
import { GROUND_ID, type AssemblySpec, type BodyState, type JointState } from './types';

interface BodyRecord {
  id: string;
  halfExtents: readonly [number, number, number];
  rest: { x: number; y: number; z: number };
  kinematic: boolean;
  body: RAPIER.RigidBody;
  collider: RAPIER.Collider;
}

interface JointRecord {
  spec: AssemblySpec['joints'][number];
  joint: RAPIER.ImpulseJoint | null;
  hinged?: boolean;
}

/**
 * Generic rigid assembly: dynamic bodies, breakable fixed joints, and a
 * kinematic ground body. Callers (landmark earthquakes, later part
 * decompositions) own the break policy and may call `breakJoint` after
 * reading `getJoints()` / body poses. The layer also auto-breaks a joint
 * when its measured separation or relative angle exceeds the authored
 * thresholds, so a detached cluster always falls under gravity.
 */
export async function createBreakableAssembly(spec: AssemblySpec) {
  await ensureRapier();
  if (spec.bodies.length === 0) throw new Error('assembly needs at least one body');
  const world = new RAPIER.World({ x: spec.gravity[0], y: spec.gravity[1], z: spec.gravity[2] });
  if (spec.solverIterations && spec.solverIterations > 0) {
    world.numSolverIterations = spec.solverIterations;
  }
  world.timestep = spec.fixedTimestep;

  const [ghx, ghy, ghz] = spec.groundHalfExtents;
  const groundBody = world.createRigidBody(
    RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(0, 0, -ghz),
  );
  world.createCollider(
    RAPIER.ColliderDesc.cuboid(ghx, ghy, ghz).setFriction(spec.friction).setRestitution(spec.restitution),
    groundBody,
  );
  let ground = { x: 0, y: 0, z: -ghz };

  const bodies = new Map<string, BodyRecord>();
  const canSleep = spec.canSleep === true;
  const ccd = spec.ccd !== false;
  for (const bodySpec of spec.bodies) {
    if (bodySpec.id === GROUND_ID) throw new Error(`${GROUND_ID} is reserved`);
    if (bodies.has(bodySpec.id)) throw new Error(`duplicate body id ${bodySpec.id}`);
    const [hx, hy, hz] = bodySpec.halfExtents;
    if (hx <= 0 || hy <= 0 || hz <= 0) throw new Error(`body ${bodySpec.id} has a non-positive extent`);
    const desc = (bodySpec.kinematic
      ? RAPIER.RigidBodyDesc.kinematicPositionBased()
      : RAPIER.RigidBodyDesc.dynamic())
      .setTranslation(bodySpec.position[0], bodySpec.position[1], bodySpec.position[2])
      .setLinearDamping(spec.linearDamping)
      .setAngularDamping(spec.angularDamping)
      .setCcdEnabled(ccd)
      .setCanSleep(canSleep && !bodySpec.kinematic)
      .setSleeping(canSleep && !bodySpec.kinematic);
    const body = world.createRigidBody(desc);
    const collider = world.createCollider(
      RAPIER.ColliderDesc.cuboid(hx, hy, hz)
        .setFriction(spec.friction)
        .setRestitution(spec.restitution)
        .setDensity(bodySpec.density ?? spec.density)
        .setEnabled(!bodySpec.kinematic),
      body,
    );
    bodies.set(bodySpec.id, {
      id: bodySpec.id,
      halfExtents: [hx, hy, hz],
      rest: { x: bodySpec.position[0], y: bodySpec.position[1], z: bodySpec.position[2] },
      kinematic: !!bodySpec.kinematic,
      body,
      collider,
    });
  }

  const joints: JointRecord[] = spec.joints.map((joint) => ({ spec: joint, joint: null }));

  function bodyOf(id: string): RAPIER.RigidBody {
    if (id === GROUND_ID) return groundBody;
    const record = bodies.get(id);
    if (!record) throw new Error(`unknown body ${id}`);
    return record.body;
  }

  function spawnJoint(record: JointRecord) {
    const joint = world.createImpulseJoint(
      RAPIER.JointData.fixed(
        vec(record.spec.anchorA),
        { x: 0, y: 0, z: 0, w: 1 },
        vec(record.spec.anchorB),
        { x: 0, y: 0, z: 0, w: 1 },
      ),
      bodyOf(record.spec.bodyA),
      bodyOf(record.spec.bodyB),
      true,
    );
    joint.setContactsEnabled(false);
    record.joint = joint;
    record.hinged = false;
  }

  /**
   * Replace an intact fixed joint by a revolute plastic hinge about `axis`
   * (world frame ~ body A frame at yield). A zero-velocity motor capped at
   * `maxTorque` resists rotation up to the plastic moment and then lets the
   * member bend with a permanent set, so ductile steel bends progressively
   * instead of snapping. The hinge fractures at `hingeBreakAngle`.
   */
  function yieldJoint(id: string, axis: { x: number; y: number; z: number }, maxTorque: number, factor = 1e3): boolean {
    const record = joints.find((entry) => entry.spec.id === id);
    if (!record?.joint || record.hinged) return false;
    world.removeImpulseJoint(record.joint, true);
    const a = bodyOf(record.spec.bodyA);
    const r = a.rotation();
    // Express the world axis in body A's frame (inverse rotation).
    const q = [-r.x, -r.y, -r.z, r.w] as const;
    const v = [axis.x, axis.y, axis.z] as const;
    const t = [2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]), 2 * (q[0] * v[1] - q[1] * v[0])];
    const local = {
      x: v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]),
      y: v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]),
      z: v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0]),
    };
    const joint = world.createImpulseJoint(
      RAPIER.JointData.revolute(vec(record.spec.anchorA), vec(record.spec.anchorB), local),
      a,
      bodyOf(record.spec.bodyB),
      true,
    ) as RAPIER.RevoluteImpulseJoint;
    joint.setContactsEnabled(false);
    // Rigid-plastic hinge: a zero-velocity motor capped at the plastic moment.
    joint.configureMotorVelocity(0, factor);
    joint.setMotorMaxForce(maxTorque);
    record.joint = joint;
    record.hinged = true;
    return true;
  }

  for (const record of joints) {
    if (record.spec.bodyA !== GROUND_ID && !bodies.has(record.spec.bodyA)) {
      throw new Error(`joint ${record.spec.id} references a missing body`);
    }
    if (record.spec.bodyB !== GROUND_ID && !bodies.has(record.spec.bodyB)) {
      throw new Error(`joint ${record.spec.id} references a missing body`);
    }
    if (record.spec.breakSeparation <= 0 || record.spec.breakAngle <= 0) {
      throw new Error(`joint ${record.spec.id} needs positive break limits`);
    }
    spawnJoint(record);
  }

  let disposed = false;
  let accumulator = 0;
  let maxSeparation = 0;
  let maxAngle = 0;
  let groundMoved = false;
  let lastStepProfile = { worldMs: 0, breakMs: 0, steps: 0 };

  function isDynamic(record: { body: RAPIER.RigidBody; kinematic: boolean }): boolean {
    return record.body.bodyType() === RAPIER.RigidBodyType.Dynamic;
  }

  function wakeAll() {
    for (const record of bodies.values()) if (isDynamic(record)) record.body.wakeUp();
  }

  function sleepingAll(): boolean {
    for (const record of bodies.values()) {
      if (isDynamic(record) && !record.body.isSleeping()) return false;
    }
    return true;
  }

  function sleepIdle(linearThreshold = 0.04, angularThreshold = 0.08) {
    for (const record of bodies.values()) {
      if (!isDynamic(record)) continue;
      const v = record.body.linvel();
      const w = record.body.angvel();
      if (hypot3(v.x, v.y, v.z) <= linearThreshold && hypot3(w.x, w.y, w.z) <= angularThreshold) {
        record.body.sleep();
      }
    }
  }

  /**
   * Safety net for extreme shaking: caps linear/angular speed (scaled down, direction kept)
   * and parks any body that leaves the ground slab or falls below `minZ`, so nothing can
   * tunnel away or integrate to infinity. Returns the number of bodies touched.
   */
  function clampMotion(maxLinear: number, maxAngular: number, minZ = -Infinity): number {
    let touched = 0;
    for (const record of bodies.values()) {
      const body = record.body;
      const t = body.translation();
      const v = body.linvel();
      const w = body.angvel();
      const finite = Number.isFinite(t.x + t.y + t.z + v.x + v.y + v.z + w.x + w.y + w.z);
      if (!finite || Math.abs(t.x) > ghx || Math.abs(t.y) > ghy || t.z < minZ) {
        if (body.gravityScale() !== 0 || hypot3(v.x, v.y, v.z) > 0) {
          if (!finite) body.setTranslation({ x: 0, y: 0, z: minZ }, true);
          body.setLinvel({ x: 0, y: 0, z: 0 }, true);
          body.setAngvel({ x: 0, y: 0, z: 0 }, true);
          body.setGravityScale(0, true);
          touched += 1;
        }
        continue;
      }
      const sv = hypot3(v.x, v.y, v.z);
      if (sv > maxLinear) {
        const k = maxLinear / sv;
        body.setLinvel({ x: v.x * k, y: v.y * k, z: v.z * k }, true);
        touched += 1;
      }
      const sw = hypot3(w.x, w.y, w.z);
      if (sw > maxAngular) {
        const k = maxAngular / sw;
        body.setAngvel({ x: w.x * k, y: w.y * k, z: w.z * k }, true);
        touched += 1;
      }
    }
    return touched;
  }

  /**
   * Energy loss at ground contact: if a body is at or below the ground top
   * (plus a little slack) and is moving upward, scale that upward speed by
   * `restitution` and kill tiny hops so debris does not bounce away.
   */
  function dampenGroundBounce(groundTop: number, restitution: number, contactSlack: number): number {
    let touched = 0;
    const rest = Math.min(Math.max(0, restitution), 1);
    for (const record of bodies.values()) {
      if (!isDynamic(record) || !record.body.isEnabled()) continue;
      const t = record.body.translation();
      const v = record.body.linvel();
      const bottom = t.z - record.halfExtents[2];
      if (bottom > groundTop + contactSlack) continue;
      if (v.z <= 0) continue;
      const damped = v.z * rest < 0.4 ? 0 : v.z * rest;
      record.body.setLinvel({ x: v.x * 0.85, y: v.y * 0.85, z: damped }, true);
      touched += 1;
    }
    return touched;
  }

  function sleepAll() {
    for (const record of bodies.values()) if (isDynamic(record)) record.body.sleep();
  }

  function activateBody(id: string): boolean {
    const record = bodies.get(id);
    if (!record || isDynamic(record)) return false;
    record.body.setBodyType(RAPIER.RigidBodyType.Dynamic, true);
    record.collider.setEnabled(true);
    record.body.wakeUp();
    return true;
  }

  function jointBodiesSleeping(record: JointRecord): boolean {
    if (!canSleep) return false;
    const a = record.spec.bodyA === GROUND_ID ? true : bodies.get(record.spec.bodyA)!.body.isSleeping();
    const b = record.spec.bodyB === GROUND_ID ? true : bodies.get(record.spec.bodyB)!.body.isSleeping();
    return a && b;
  }

  function poseOf(record: BodyRecord): BodyState {
    const t = record.body.translation();
    const r = record.body.rotation();
    return { id: record.id, position: [t.x, t.y, t.z], rotation: [r.x, r.y, r.z, r.w] };
  }

  function jointError(record: JointRecord): { separation: number; angle: number } {
    const a = poseFor(record.spec.bodyA);
    const b = poseFor(record.spec.bodyB);
    const pa = transformPoint(a.position, a.rotation, record.spec.anchorA);
    const pb = transformPoint(b.position, b.rotation, record.spec.anchorB);
    return {
      separation: hypot3(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]),
      angle: relativeAngle(a.rotation, b.rotation),
    };
  }

  function poseFor(id: string): BodyState {
    if (id === GROUND_ID) {
      const t = groundBody.translation();
      const r = groundBody.rotation();
      return { id, position: [t.x, t.y, t.z], rotation: [r.x, r.y, r.z, r.w] };
    }
    return poseOf(bodies.get(id)!);
  }

  function breakJoint(id: string): boolean {
    const record = joints.find((entry) => entry.spec.id === id);
    if (!record?.joint) return false;
    world.removeImpulseJoint(record.joint, true);
    record.joint = null;
    return true;
  }

  function cachedPose(id: string, poses: Map<string, BodyState>): BodyState {
    const existing = poses.get(id);
    if (existing) return existing;
    const pose = poseFor(id);
    poses.set(id, pose);
    return pose;
  }

  function jointErrorWith(record: JointRecord, poses: Map<string, BodyState>): { separation: number; angle: number } {
    const a = cachedPose(record.spec.bodyA, poses);
    const b = cachedPose(record.spec.bodyB, poses);
    const pa = transformPoint(a.position, a.rotation, record.spec.anchorA);
    const pb = transformPoint(b.position, b.rotation, record.spec.anchorB);
    return {
      separation: hypot3(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]),
      angle: relativeAngle(a.rotation, b.rotation),
    };
  }

  function autoBreak(): string[] {
    const broken: string[] = [];
    const poses = new Map<string, BodyState>();
    for (const record of joints) {
      if (!record.joint) continue;
      if (jointBodiesSleeping(record)) continue;
      const error = jointErrorWith(record, poses);
      maxSeparation = Math.max(maxSeparation, error.separation);
      maxAngle = Math.max(maxAngle, error.angle);
      const angleLimit = record.hinged ? (record.spec.hingeBreakAngle ?? record.spec.breakAngle) : record.spec.breakAngle;
      if (error.separation < record.spec.breakSeparation && error.angle < angleLimit) continue;
      breakJoint(record.spec.id);
      broken.push(record.spec.id);
    }
    return broken;
  }

  const assembly = {
    get disposed() {
      return disposed;
    },
    get bodyCount() {
      return bodies.size;
    },
    get jointCount() {
      return joints.length;
    },
    get timestep() {
      return spec.fixedTimestep;
    },
    get maxPoseError() {
      return { separation: maxSeparation, angle: maxAngle };
    },
    get lastStepProfile() {
      return lastStepProfile;
    },
    setGroundTranslation(x: number, y: number, z = -ghz) {
      if (disposed) return;
      ground = { x, y, z };
      groundBody.setNextKinematicTranslation({ x, y, z });
      groundMoved = true;
      if (spec.movingSolverIterations) world.numSolverIterations = spec.movingSolverIterations;
      if (canSleep) wakeAll();
    },
    wakeAll,
    sleepIdle,
    sleepAll,
    clampMotion,
    dampenGroundBounce,
    activateBody,
    setSolverIterations(niter: number) {
      if (niter > 0) world.numSolverIterations = niter;
    },
    step(dt: number): string[] {
      if (disposed) return [];
      const step = spec.fixedTimestep;
      accumulator += Math.min(Number.isFinite(dt) ? Math.max(0, dt) : 0, 0.05);
      const broken: string[] = [];
      let guard = 0;
      while (accumulator >= step && guard < 4) {
        // A fully sleeping assembly should not be stepped: even a no-op
        // kinematic write or residual joint impulse can wake every clump.
        if (canSleep && !groundMoved && sleepingAll()) {
          accumulator -= step;
          guard += 1;
          continue;
        }
        if (groundMoved) groundBody.setNextKinematicTranslation(ground);
        world.timestep = step;
        const worldStart = performance.now();
        world.step();
        const worldMs = performance.now() - worldStart;
        const breakStart = performance.now();
        broken.push(...autoBreak());
        const breakMs = performance.now() - breakStart;
        lastStepProfile = { worldMs, breakMs, steps: 1 };
        groundMoved = false;
        accumulator -= step;
        guard += 1;
      }
      if (guard === 4) accumulator = 0;
      return broken;
    },
    breakJoint,
    yieldJoint,
    disableBody(id: string) {
      const record = bodies.get(id);
      if (!record) throw new Error(`unknown body ${id}`);
      record.body.setEnabled(false);
    },
    applyImpulse(id: string, impulse: { x: number; y: number; z: number }, point?: { x: number; y: number; z: number }) {
      const record = bodies.get(id);
      if (!record) throw new Error(`unknown body ${id}`);
      if (point) record.body.applyImpulseAtPoint(impulse, point, true);
      else record.body.applyImpulse(impulse, true);
    },
    applyAngularImpulse(id: string, torque: { x: number; y: number; z: number }) {
      const record = bodies.get(id);
      if (!record) throw new Error(`unknown body ${id}`);
      record.body.applyTorqueImpulse(torque, true);
    },
    getBodies(): BodyState[] {
      if (disposed) throw new Error('assembly is disposed');
      return [...bodies.values()].map(poseOf);
    },
    getBody(id: string): BodyState {
      if (disposed) throw new Error('assembly is disposed');
      const record = bodies.get(id);
      if (!record) throw new Error(`unknown body ${id}`);
      return poseOf(record);
    },
    sleepingCount(): number {
      let count = 0;
      for (const record of bodies.values()) if (record.body.isSleeping()) count += 1;
      return count;
    },
    /** Linear velocity of a body (zero for unknown ids). */
    bodyVelocity(id: string): [number, number, number] {
      const record = bodies.get(id);
      if (!record) throw new Error(`unknown body ${id}`);
      const v = record.body.linvel();
      return [v.x, v.y, v.z];
    },
    /** True while the body is simulated (not kinematic, parked, or disabled). */
    isBodyDynamic(id: string): boolean {
      const record = bodies.get(id);
      return !!record && record.body.isEnabled() && isDynamic(record);
    },
    bodyMass(id: string): number {
      const record = bodies.get(id);
      if (!record) throw new Error(`unknown body ${id}`);
      return record.body.mass();
    },
    bodyHalfExtents(id: string): readonly [number, number, number] {
      const record = bodies.get(id);
      if (!record) throw new Error(`unknown body ${id}`);
      return record.halfExtents;
    },
    getJoints(): JointState[] {
      if (disposed) throw new Error('assembly is disposed');
      return joints.map((record) => {
        const error = record.joint ? jointError(record) : { separation: 0, angle: 0 };
        return {
          id: record.spec.id,
          bodyA: record.spec.bodyA,
          bodyB: record.spec.bodyB,
          intact: record.joint !== null,
          separation: error.separation,
          angle: error.angle,
          breakSeparation: record.spec.breakSeparation,
          breakAngle: record.spec.breakAngle,
          hinged: !!record.hinged,
        };
      });
    },
    reset() {
      if (disposed) throw new Error('assembly is disposed');
      if (spec.solverIterations && spec.solverIterations > 0) {
        world.numSolverIterations = spec.solverIterations;
      }
      accumulator = 0;
      maxSeparation = 0;
      maxAngle = 0;
      ground = { x: 0, y: 0, z: -ghz };
      groundBody.setTranslation(ground, true);
      groundBody.setNextKinematicTranslation(ground);
      for (const record of bodies.values()) {
        record.body.setEnabled(true);
        if (record.kinematic) {
          record.body.setBodyType(RAPIER.RigidBodyType.KinematicPositionBased, true);
          record.collider.setEnabled(false);
        } else {
          record.body.setBodyType(RAPIER.RigidBodyType.Dynamic, true);
          record.collider.setEnabled(true);
        }
        record.body.setTranslation(record.rest, true);
        record.body.setRotation({ x: 0, y: 0, z: 0, w: 1 }, true);
        record.body.setGravityScale(1, true);
        if (!record.kinematic) {
          record.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
          record.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
          if (canSleep) record.body.sleep();
        }
      }
      groundMoved = false;
      for (const record of joints) {
        if (record.joint) {
          world.removeImpulseJoint(record.joint, true);
          record.joint = null;
        }
        spawnJoint(record);
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      world.free();
    },
  };

  return assembly;
}

export type BreakableAssembly = Awaited<ReturnType<typeof createBreakableAssembly>>;
