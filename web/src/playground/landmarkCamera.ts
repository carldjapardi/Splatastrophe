import { Vec3 } from 'playcanvas';
import type { Entity } from 'playcanvas';
import type { LandmarkEntry, LandmarkMotionSpec } from './catalog';

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));
type CameraMode = 'orbit' | 'walk' | 'driver';

export function bindLandmarkCamera(
  camera: Entity, canvas: HTMLCanvasElement, preset: LandmarkEntry['camera'], motion: LandmarkMotionSpec,
  height: number, bridge: boolean, followBridge: (point: Vec3, out: Vec3) => void, options: AddEventListenerOptions,
) {
  const stage = canvas.parentElement!;
  const controls = document.querySelector<HTMLElement>('#landmark-camera')!;
  const positionControl = document.querySelector<HTMLElement>('#view-position')!;
  const pad = document.querySelector<HTMLElement>('#view-pad')!;
  const marker = document.querySelector<HTMLElement>('#view-marker')!;
  const windshield = document.querySelector<HTMLElement>('#driver-frame')!;
  const focus = new Vec3(...preset.target);
  const up = new Vec3(0, 0, 1);
  const eye = new Vec3();
  const eyeTarget = new Vec3();
  const displacedEye = new Vec3();
  let mode: CameraMode = 'orbit';
  let yaw = preset.yaw, pitch = preset.pitch, zoom = 1;
  let orbitDistance = preset.distance;
  let mapX = 0, mapY = 0;
  const clearance = Math.max(.16 * Math.min(motion.halfDepth, motion.halfWidth), .09 * height);
  const walkHalfWidth = motion.halfWidth + clearance;
  const walkHalfDepth = motion.halfDepth + clearance;
  const buttons = {
    orbit: document.querySelector<HTMLButtonElement>('#view-orbit')!,
    walk: document.querySelector<HTMLButtonElement>('#view-walk')!,
    driver: document.querySelector<HTMLButtonElement>('#view-driver')!,
  };

  function place() {
    const horizontal = Math.cos(pitch);
    const dx = horizontal * Math.cos(yaw), dy = horizontal * Math.sin(yaw), dz = Math.sin(pitch);
    if (mode === 'orbit') {
      const distance = zoom * orbitDistance * Math.max(1, stage.clientHeight / Math.max(stage.clientWidth, 1));
      camera.setPosition(focus.x + distance * dx, focus.y + distance * dy, focus.z + distance * dz);
      camera.lookAt(focus, up);
      return;
    }

    if (bridge) {
      // A parabola through the sampled roadway elevations in the bridge export.
      const station = .44 * mapX;
      const edge = mode === 'driver' ? .003 + .0018 * mapY : .0074 * Math.sign(mapY || 1);
      eye.set(station, edge, .04085 - .0324 * station * station + .0009);
      followBridge(eye, displacedEye);
    } else {
      const [x, y, z] = motion.base;
      eye.set(x + mapX * walkHalfWidth, y + mapY * walkHalfDepth, z + (preset.eyeHeight ?? .055 * height));
      displacedEye.copy(eye);
    }
    camera.setPosition(displacedEye);
    eyeTarget.set(displacedEye.x + dx, displacedEye.y + dy, displacedEye.z + dz);
    camera.lookAt(eyeTarget, up);
  }

  function updateMarker() {
    const padY = bridge ? mapY * .32 : mapY;
    marker.style.left = `${50 + 38 * mapX}%`;
    marker.style.top = `${50 - 38 * padY}%`;
  }

  function select(next: CameraMode) {
    mode = next;
    zoom = 1;
    orbitDistance = preset.distance;
    focus.set(...preset.target);
    const pointOfView = mode !== 'orbit';
    for (const key of Object.keys(buttons) as CameraMode[]) buttons[key].setAttribute('aria-pressed', String(key === mode));
    positionControl.hidden = !pointOfView;
    windshield.hidden = mode !== 'driver';
    canvas.setAttribute('aria-label', pointOfView ? 'Building viewer. Drag to look around.' : 'Building viewer. Drag to orbit and scroll to zoom.');
    camera.camera!.fov = pointOfView ? 63 : 45;
    camera.camera!.nearClip = pointOfView ? bridge ? .00016 : Math.max(.00001, height / 1100) : preset.distance / 75;
    yaw = preset.yaw;
    pitch = preset.pitch;
    if (pointOfView && bridge) {
      mapX = -.29;
      mapY = .55;
      yaw = 0;
      pitch = .02;
    } else if (pointOfView) {
      const x = Math.cos(yaw), y = Math.sin(yaw);
      const limit = Math.max(Math.abs(x), Math.abs(y));
      mapX = x / limit;
      mapY = y / limit;
      yaw = Math.atan2(-mapY * walkHalfDepth, -mapX * walkHalfWidth);
      pitch = .15;
    }
    updateMarker();
    place();
  }

  function adjustZoom(factor: number) {
    zoom = clamp(zoom * factor, .2, 5);
    if (mode !== 'orbit') camera.camera!.fov = clamp(63 * zoom, 22, 82);
    place();
  }

  function move(x: number, y: number) {
    mapX = clamp(x, -1, 1);
    mapY = clamp(y, -1, 1);
    if (!bridge) {
      // Keep eye-level navigation outside the model's footprint.
      if (Math.abs(mapX) > Math.abs(mapY)) mapX = Math.sign(mapX);
      else mapY = Math.sign(mapY || 1);
    }
    updateMarker();
    place();
  }

  function positionFromPointer(event: PointerEvent) {
    const rect = pad.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width - .5) / .38;
    const y = (.5 - (event.clientY - rect.top) / rect.height) / (bridge ? .12 : .38);
    move(x, y);
  }

  pad.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    pad.focus();
    pad.setPointerCapture(event.pointerId);
    positionFromPointer(event);
  }, options);
  pad.addEventListener('pointermove', event => {
    if (pad.hasPointerCapture(event.pointerId)) positionFromPointer(event);
  }, options);
  const steps = new Map([['ArrowUp', [0, .16]], ['ArrowDown', [0, -.16]], ['ArrowLeft', [-.16, 0]], ['ArrowRight', [.16, 0]]]);
  pad.addEventListener('keydown', event => {
    const step = steps.get(event.key);
    if (!step) return;
    event.preventDefault();
    move(mapX + step[0], mapY + step[1]);
  }, options);

  let pointer: { id: number; x: number; y: number } | undefined;
  canvas.addEventListener('pointerdown', event => {
    if (pointer || event.button !== 0) return;
    pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
    canvas.setPointerCapture(event.pointerId);
  }, options);
  canvas.addEventListener('pointermove', event => {
    if (pointer?.id !== event.pointerId) return;
    yaw -= (event.clientX - pointer.x) * .007;
    pitch = clamp(pitch + (event.clientY - pointer.y) * .007, -1.4, 1.4);
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    place();
  }, options);
  canvas.addEventListener('lostpointercapture', event => {
    if (pointer?.id === event.pointerId) pointer = undefined;
  }, options);
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    adjustZoom(Math.exp(event.deltaY * .001));
  }, { ...options, passive: false });

  for (const key of Object.keys(buttons) as CameraMode[]) buttons[key].addEventListener('click', () => select(key), options);
  document.querySelector('#view-zoom-in')!.addEventListener('click', () => adjustZoom(1 / 1.3), options);
  document.querySelector('#view-zoom-out')!.addEventListener('click', () => adjustZoom(1.3), options);
  document.querySelector('#landmark-reset')!.addEventListener('click', () => select(mode), options);
  buttons.driver.hidden = !bridge;
  positionControl.dataset.layout = bridge ? 'roadway' : 'perimeter';
  controls.hidden = false;
  select('orbit');
  return {
    place,
    frameOski(faceX: number, span: number, groundTop: number) {
      select('orbit');
      focus.set(motion.base[0] + faceX * .5 - .15 * span, motion.base[1], motion.base[2] + groundTop + .54 * span);
      orbitDistance = 2.35 * Math.max(span, Math.abs(faceX) + .55 * span);
      yaw = -1.05;
      pitch = .13;
      place();
    },
    /** Cat and building together: the cat sits on the -x side and swats toward +y. */
    frameCat(centerX: number, size: number, groundTop: number) {
      select('orbit');
      focus.set(motion.base[0] + centerX, motion.base[1] + .12 * size, motion.base[2] + groundTop + .36 * size);
      orbitDistance = 1.9 * size;
      yaw = -1.1;
      pitch = .3;
      place();
    },
    frameWater(scale: number, groundTop: number) {
      select('orbit');
      // 12 m seaward and 65 m out frames a building-sized landmark with its approaching water;
      // a statue a few metres tall would be a speck at that range, so both stay within its height,
      // while wide, low landmarks (the Colosseum) keep the camera outside their footprint.
      focus.set(motion.base[0], motion.base[1] - Math.min(12 * scale, .5 * height), motion.base[2] + groundTop + .08 * height);
      orbitDistance = Math.max(.95 * height, 2.9 * Math.max(motion.halfWidth, motion.halfDepth), Math.min(65 * scale, 3 * height));
      yaw = -1.05;
      pitch = .3;
      place();
    },
    update() { if (bridge && mode !== 'orbit') place(); },
    dispose() { controls.hidden = true; windshield.hidden = true; },
  };
}
