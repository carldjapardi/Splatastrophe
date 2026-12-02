import { Application, Asset, Color, Entity, FILLMODE_NONE, RESOLUTION_AUTO, StandardMaterial, Vec3 } from './vendor/playcanvas.mjs';
import RAPIER from './vendor/rapier.mjs';
import { createWall } from './wall.js';

const status = document.querySelector('#status');
const canvas = document.querySelector('canvas');
const description = document.querySelector('#description');
const drop = document.querySelector('#drop');
const release = document.querySelector('#release');
const buttons = [...document.querySelectorAll('[data-view]')];
const requested = new URLSearchParams(location.search).get('landmark');
const reference = ['westmount-city-hall', 'sather-tower'].includes(requested) ? requested : null;
document.querySelector(`[data-landmark="${reference ?? 'montreal'}"]`).setAttribute('aria-current', 'page');
const notes = {
  wall: 'This test releases 15 facing blocks from the lower shaft. Gravity and contact move the debris and reveal the stairwell behind it.',
  cutaway: 'Modeled concrete columns, switchback stairs, and landings sit inside the open shaft. Drag to orbit or scroll to zoom.',
  exterior: 'The original photo-derived splat at the same camera angle.',
  block: 'A photographed front over a 24 cm-deep sample. Drop it to see the sides, back, and contact with the floor.',
};

function orbit(app, camera) {
  let yaw, pitch, zoom = 1, dragging, view;
  const up = new Vec3(0, 0, 1);
  function position() {
    if (!view) return;
    const { target } = view;
    const distance = view.distance * zoom * Math.max(1, canvas.clientHeight / Math.max(1, canvas.clientWidth));
    const span = distance * Math.cos(pitch);
    camera.setPosition(target.x + span * Math.cos(yaw), target.y + span * Math.sin(yaw),
      target.z + distance * Math.sin(pitch));
    camera.lookAt(target, up);
    camera.camera.nearClip = distance / 120;
    camera.camera.farClip = distance * 30;
  }
  canvas.addEventListener('pointerdown', event => {
    dragging = event.pointerId;
    canvas.setPointerCapture(dragging);
  });
  canvas.addEventListener('pointermove', event => {
    if (dragging !== event.pointerId) return;
    yaw -= event.movementX * .008;
    pitch = Math.max(-1.2, Math.min(1.2, pitch + event.movementY * .008));
    position();
  });
  canvas.addEventListener('lostpointercapture', () => { dragging = undefined; });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    zoom = Math.min(3, Math.max(.45, zoom * Math.exp(event.deltaY * .001)));
    position();
  }, { passive: false });
  new ResizeObserver(() => {
    app.resizeCanvas();
    position();
  }).observe(canvas);
  return preset => {
    view = preset;
    yaw = preset.yaw;
    pitch = preset.pitch;
    zoom = 1;
    position();
  };
}

async function showReference(load, camera, evidence) {
  const controls = buttons.filter(button => ['cutaway', 'exterior'].includes(button.dataset.view));
  for (const button of buttons) button.hidden = !controls.includes(button);
  controls.find(button => button.dataset.view === 'cutaway').textContent = 'Interior cutaway';
  document.querySelector('h1').textContent = `Inside ${evidence.name}`;
  document.querySelector('.intro').textContent = 'Compare the original exterior with a cutaway from the same camera.';
  document.querySelector('.credit').textContent = evidence.attribution;
  const [exterior, cutaway, interior] = await Promise.all([
    load('exterior.sog'), load('cutaway.sog'), evidence.interior_splats ? load('interior.ply') : null,
  ]);
  function select(view) {
    const showInside = view === 'cutaway';
    exterior.enabled = !showInside;
    cutaway.enabled = showInside;
    if (interior) interior.enabled = showInside;
    description.textContent = showInside ? evidence.description : notes.exterior;
    status.textContent = showInside ? 'Cutaway ready' : 'Exterior ready';
    controls.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.view === view)));
  }
  const preset = { target: new Vec3(...evidence.camera_target), distance: evidence.camera_distance,
    yaw: evidence.camera_yaw, pitch: evidence.camera_pitch };
  controls.forEach(button => button.addEventListener('click', () => select(button.dataset.view)));
  document.querySelector('#reset').addEventListener('click', () => camera(preset));
  camera(preset);
  select('cutaway');
}

async function start() {
  const prefix = reference ? `${reference}/` : '';
  const response = await fetch(`${prefix}evidence.json`);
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
  const setCamera = orbit(app, camera);

  const load = file => new Promise((resolve, reject) => {
    const asset = new Asset(file, 'gsplat', { url: prefix + file });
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
  if (reference) {
    await showReference(load, setCamera, evidence);
    return;
  }

  const [exterior, cutaway, bay, interior, block] = await Promise.all([
    load('exterior.sog'), load('cutaway.sog'), load('bay.sog'), load('interior.ply'), load('block.ply'), RAPIER.init(),
  ]);
  const floorMaterial = new StandardMaterial();
  floorMaterial.emissive.set(.17, .21, .21);
  floorMaterial.useLighting = false;
  floorMaterial.update();
  function addFloor(root, [width, depth], [x, y]) {
    const floor = new Entity('Test floor');
    floor.addComponent('render', { type: 'box', material: floorMaterial });
    floor.setLocalScale(width, depth, .06);
    floor.setLocalPosition(x, y, -.03);
    root.addChild(floor);
    return floor;
  }
  const floor = addFloor(app.root, [2.6, 2.6], [0, 0]);
  const wall = await createWall({ app, load, evidence, status, addFloor });
  release.addEventListener('click', wall.release);
  app.on('update', wall.update);

  const physics = new RAPIER.World({ x: 0, y: 0, z: -9.81 });
  physics.timestep = 1 / 120;
  const [width, depth, height] = evidence.block_m;
  const body = physics.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setCcdEnabled(true));
  physics.createCollider(RAPIER.ColliderDesc.cuboid(width / 2, depth / 2, height / 2)
    .setFriction(.70).setRestitution(.10), body);
  physics.createCollider(RAPIER.ColliderDesc.cuboid(1.3, 1.3, .03).setTranslation(0, 0, -.03));

  let view, accumulator = 0, dropping = false;
  const shaft = new Vec3(...evidence.camera_target);
  const bayTarget = new Vec3(...evidence.bay.camera_target);
  const presets = {
    block: { target: new Vec3(0, 0, .45), distance: 2.7, yaw: -1.04, pitch: .12 },
    wall: { target: bayTarget, distance: .32, yaw: evidence.bay.alignment.yawRadians - 1.23, pitch: .12 },
    shaft: { target: shaft, distance: .43, yaw: evidence.camera_yaw, pitch: .12 },
  };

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
    setCamera(presets[view] ?? presets.shaft);
  }

  function select(next) {
    const keepCamera = (view === 'exterior' || view === 'cutaway') && (next === 'exterior' || next === 'cutaway');
    view = next;
    exterior.enabled = view === 'exterior';
    cutaway.enabled = view === 'cutaway';
    bay.enabled = wall.root.enabled = view === 'wall';
    interior.enabled = view === 'cutaway' || view === 'wall';
    block.enabled = floor.enabled = view === 'block';
    drop.hidden = view !== 'block';
    release.hidden = view !== 'wall';
    description.textContent = notes[view];
    buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.view === view)));
    if (view === 'block') resetBlock();
    else if (view === 'wall') {
      dropping = false;
      wall.reset();
    } else {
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
  buttons.forEach(button => button.addEventListener('click', () => select(button.dataset.view)));
  document.querySelector('#reset').addEventListener('click', () => {
    if (view === 'block') resetBlock();
    if (view === 'wall') wall.reset();
    resetCamera();
  });
  select('wall');
}

start().catch(error => {
  status.textContent = 'The prototype could not load.';
  console.error(error);
});
