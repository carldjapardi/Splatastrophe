import { Entity } from './vendor/playcanvas.mjs';
import RAPIER from './vendor/rapier.mjs';

const vector = ([x, y, z]) => ({ x, y, z });

export function createWall({ app, load, evidence, status, addFloor }) {
  const { blocks, alignment } = evidence.bay;
  const { originInMeters: [x, y], yawRadians: yaw, heightMeters: scale } = alignment;
  const root = new Entity('Montréal masonry bay');
  const c = Math.cos(yaw), s = Math.sin(yaw);
  root.setLocalScale(1 / scale, 1 / scale, 1 / scale);
  root.setLocalEulerAngles(0, 0, yaw * 180 / Math.PI);
  root.setLocalPosition((c * x - s * y) / scale, (s * x + c * y) / scale, 0);
  app.root.addChild(root);
  addFloor(root, [6, 5.4], [0, -5.5]);

  const physics = new RAPIER.World({ x: 0, y: 0, z: -9.81 });
  physics.timestep = 1 / 120;
  const [width, depth, height] = evidence.block_m;
  physics.createCollider(RAPIER.ColliderDesc.cuboid(3, 2.7, .03).setTranslation(0, -5.5, -.03).setFriction(.85));
  physics.createCollider(RAPIER.ColliderDesc.cuboid(1.8, .12, 4).setTranslation(.22, -2.70, 4));

  let released = 0, elapsed = 0, accumulator = 0, playing = false;
  return Promise.all(blocks.map(async (member) => {
    const model = await load(member.file);
    model.reparent(root);
    model.enabled = true;
    const center = vector(member.center);
    const body = physics.createRigidBody(RAPIER.RigidBodyDesc.fixed().setTranslation(center.x, center.y, center.z)
      .setCcdEnabled(true).setLinearDamping(.08).setAngularDamping(.26));
    physics.createCollider(RAPIER.ColliderDesc.cuboid(width / 2, depth / 2, height / 2)
      .setDensity(1850).setFriction(.75).setRestitution(.11), body);
    return { model, body, center, time: member.release_at };
  })).then(members => {
    function reset() {
      released = elapsed = accumulator = 0;
      playing = false;
      for (const { model, center, body } of members) {
        body.setBodyType(RAPIER.RigidBodyType.Fixed, false);
        body.setTranslation(center, false);
        body.setRotation({ x: 0, y: 0, z: 0, w: 1 }, false);
        model.setLocalPosition(center.x, center.y, center.z);
        model.setLocalRotation(0, 0, 0, 1);
      }
      status.textContent = 'Wall section ready';
    }

    function release() {
      reset();
      playing = true;
    }

    function update(dt) {
      if (!playing || !root.enabled) return;
      accumulator += Math.min(dt, .05);
      while (accumulator >= physics.timestep) {
        while (released < members.length && elapsed >= members[released].time) {
          const { body } = members[released];
          body.setBodyType(RAPIER.RigidBodyType.Dynamic, true);
          // The fixture prescribes release and a small separation from the wall.
          body.setLinvel({ x: .13 * ((released % 3) - 1), y: -.77 - .09 * (released % 4), z: 0 }, true);
          body.setAngvel({ x: 1.34 + .29 * (released % 4), y: .23 * ((released % 3) - 1), z: .33 }, true);
          released++;
          status.textContent = `${released} of ${members.length} blocks released`;
        }
        physics.step();
        accumulator -= physics.timestep;
        elapsed += physics.timestep;
      }
      for (const { model, body } of members.slice(0, released)) {
        const p = body.translation(), q = body.rotation();
        model.setLocalPosition(p.x, p.y, p.z);
        model.setLocalRotation(q.x, q.y, q.z, q.w);
      }
      if (released === members.length && members.every(({ body }) => body.isSleeping())) {
        playing = false;
        status.textContent = `${members.length} blocks settled`;
      }
    }
    return { root, update, reset, release };
  });
}
