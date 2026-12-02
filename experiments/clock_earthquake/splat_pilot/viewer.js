import { Application, Asset, Color, Entity, FILLMODE_NONE, RESOLUTION_AUTO, StandardMaterial, Vec3 } from './vendor/playcanvas.mjs';
import RAPIER from './vendor/rapier.mjs';

const status = document.querySelector('#status');
const canvas = document.querySelector('canvas');
const description = document.querySelector('#description');
const drop = document.querySelector('#drop');
const buttons = [...document.querySelectorAll('[data-view]')];
const notes = {
  cutaway: 'Modeled concrete columns, switchback stairs, and landings sit inside the open shaft. Drag to orbit or scroll to zoom.',
  exterior: 'The original photo-derived splat at the same camera angle.',
  block: 'A photographed front over a 24 cm-deep sample. Drop it to see the sides, back, and contact with the floor.',
};

async function start() {
  const response = await fetch('evidence.json');
  if (!response.ok) throw new Error('Could not load the prototype settings');
  const evidence = await response.json();
  const app = new Application(canvas, { graphicsDeviceOptions: { antialias: false } });
  app.graphicsDevice.maxPixelRatio = Math.min(window.devicePixelRatio, 1.5);
  app.setCanvasFillMode(FILLMODE_NONE);
  app.setCanvasResolution(RESOLUTION_AUTO);
  const camera = new Entity('Orbit camera');
  camera.addComponent('camera', { clearColor: new Color(.105, .14, .16), fov: 40 });
  app.root.addChild(camera);
  app.start();

  const load = file => new Promise((resolve, reject) => {
    const asset = new Asset(file, 'gsplat', { url: file });
    asset.once('error', reject);
    asset.once('load', () => {
      const entity = new Entity(file);
      entity.addComponent('gsplat', { asset });
      entity.enabled = false;
      app.root.addChild(entity);
      resolve(entity);
    });
    app.assets.add(asset);
    app.assets.load(asset);
  });

  const [exterior, cutaway, interior, block] = await Promise.all([
    load('exterior.sog'), load('cutaway.sog'), load('interior.ply'), load('block.ply'), RAPIER.init(),
  ]);
  const floor = new Entity('Drop-test floor');
  const floorMaterial = new StandardMaterial();
  floorMaterial.emissive.set(.17, .21, .21);
  floorMaterial.useLighting = false;
  floorMaterial.update();
  floor.addComponent('render', { type: 'box', material: floorMaterial });
  floor.setLocalScale(2.6, 2.6, .06);
  floor.setLocalPosition(0, 0, -.03);
  app.root.addChild(floor);

  const physics = new RAPIER.World({ x: 0, y: 0, z: -9.81 });
  physics.timestep = 1 / 120;
  const [width, depth, height] = evidence.block_m;
  const body = physics.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setCcdEnabled(true));
  physics.createCollider(RAPIER.ColliderDesc.cuboid(width / 2, depth / 2, height / 2)
    .setFriction(.70).setRestitution(.10), body);
  physics.createCollider(RAPIER.ColliderDesc.cuboid(1.3, 1.3, .03).setTranslation(0, 0, -.03));

  let view, yaw, pitch, zoom, dragging, accumulator = 0, dropping = false;
  const up = new Vec3(0, 0, 1);
  const shaft = new Vec3(...evidence.camera_target);
  function positionCamera() {
    const isBlock = view === 'block';
    const target = isBlock ? new Vec3(0, 0, .45) : shaft;
    const distance = (isBlock ? 2.7 : .43) * zoom * Math.max(1, canvas.clientHeight / canvas.clientWidth);
    const span = distance * Math.cos(pitch);
    camera.setPosition(target.x + span * Math.cos(yaw), target.y + span * Math.sin(yaw),
      target.z + distance * Math.sin(pitch));
    camera.lookAt(target, up);
    camera.camera.nearClip = distance / 120;
    camera.camera.farClip = distance * 30;
  }

  function resetBlock() {
    dropping = false;
    accumulator = 0;
    body.setTranslation({ x: 0, y: 0, z: .86 }, true);
    body.setRotation({ x: 0, y: 0, z: 0, w: 1 }, true);
    body.setLinvel({ x: 0, y: 0, z: 0 }, true);
    body.setAngvel({ x: 0, y: 0, z: 0 }, true);
    block.setLocalPosition(0, 0, .86);
    block.setLocalRotation(0, 0, 0, 1);
    status.textContent = 'Masonry sample ready';
  }

  function resetCamera() {
    yaw = view === 'block' ? -1.04 : evidence.camera_yaw;
    pitch = .12;
    zoom = 1;
    positionCamera();
  }

  function select(next) {
    const keepCamera = view && view !== 'block' && next !== 'block';
    view = next;
    exterior.enabled = view === 'exterior';
    cutaway.enabled = interior.enabled = view === 'cutaway';
    block.enabled = floor.enabled = view === 'block';
    drop.hidden = view !== 'block';
    description.textContent = notes[view];
    buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.view === view)));
    if (view === 'block') resetBlock();
    else {
      dropping = false;
      status.textContent = view === 'cutaway' ? 'Cutaway ready' : 'Exterior ready';
    }
    if (!keepCamera) resetCamera();
  }

  drop.addEventListener('click', () => {
    resetBlock();
    body.setAngvel({ x: -3.1, y: .9, z: .7 }, true);
    dropping = true;
    status.textContent = 'Block falling';
  });
  app.on('update', dt => {
    if (!dropping) return;
    accumulator += Math.min(dt, .05);
    while (accumulator >= physics.timestep) {
      physics.step();
      accumulator -= physics.timestep;
    }
    const p = body.translation(), q = body.rotation();
    block.setLocalPosition(p.x, p.y, p.z);
    block.setLocalRotation(q.x, q.y, q.z, q.w);
    if (body.isSleeping()) {
      dropping = false;
      status.textContent = 'Block settled';
    }
  });
  canvas.addEventListener('pointerdown', event => {
    dragging = event.pointerId;
    canvas.setPointerCapture(dragging);
  });
  canvas.addEventListener('pointermove', event => {
    if (dragging !== event.pointerId) return;
    yaw -= event.movementX * .008;
    pitch = Math.max(-1.2, Math.min(1.2, pitch + event.movementY * .008));
    positionCamera();
  });
  canvas.addEventListener('lostpointercapture', () => { dragging = undefined; });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    zoom = Math.min(3, Math.max(.45, zoom * Math.exp(event.deltaY * .001)));
    positionCamera();
  }, { passive: false });
  new ResizeObserver(() => {
    app.resizeCanvas();
    positionCamera();
  }).observe(canvas);
  buttons.forEach(button => button.addEventListener('click', () => select(button.dataset.view)));
  document.querySelector('#reset').addEventListener('click', () => {
    if (view === 'block') resetBlock();
    resetCamera();
  });
  select('cutaway');
}

start().catch(error => {
  status.textContent = 'The prototype could not load.';
  console.error(error);
});
