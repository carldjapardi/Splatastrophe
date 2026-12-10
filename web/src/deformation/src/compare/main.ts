import { Application, Asset, Color, Entity, FILLMODE_NONE, RESOLUTION_AUTO, Vec3 } from 'playcanvas';
import { palette as clockParts } from '../../../../../experiments/semantic_parts/clock-tower-annotations.json';

type Point = [number, number, number];
type Variant = { label: string; file: string; legend?: typeof clockParts };
type Scene = {
  focus: Point;
  yaw: number;
  distance: number;
  rotation: number;
  variants: Record<string, Variant>;
};

const scenes: Record<string, Scene> = {
  'taj-mahal': {
    focus: [0.057, -3.887, 0.595],
    yaw: Math.atan2(0.99976, 0.0219),
    distance: 4.15,
    rotation: -90,
    variants: {
      masked: {
        label: 'Depth-assisted + SAM 2.1',
        file: 'results/models/taj-depth-sam.sog',
      },
      astra: {
        label: 'Calibrated Astra baseline',
        file: 'results/models/taj-astra.sog',
      },
      team: {
        label: 'Calibrated team baseline',
        file: 'results/models/taj-team.sog',
      },
      longer: {
        label: 'Depth-assisted, longer GPU run',
        file: 'results/models/taj-depth-longer.sog',
      },
    },
  },
  'montreal-clock-tower': {
    focus: [0, 0, 0.53],
    yaw: 0,
    distance: 1.55,
    rotation: 0,
    variants: {
      surface: {
        label: 'Photo-textured surface splats',
        file: 'models/clock-photo-surface.sog',
      },
      parts: {
        label: 'Visible part labels',
        file: 'results/models/clock-part-labels.sog',
        legend: clockParts,
      },
      original: {
        label: 'Original playground export',
        file: 'results/models/clock-original.sog',
      },
      dense: {
        label: 'Dense surface cleanup',
        file: 'results/models/clock-dense.sog',
      },
      silhouette: {
        label: 'Multi-view silhouette cleanup',
        file: 'results/models/clock-silhouette.sog',
      },
    },
  },
};

const scenePicker = document.querySelector<HTMLSelectElement>('#scene')!;
const variantPicker = document.querySelector<HTMLSelectElement>('#variant')!;
const stage = document.querySelector<HTMLElement>('#stage')!;
const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
const status = document.querySelector<HTMLElement>('#load-status')!;
const legend = document.querySelector<HTMLUListElement>('#part-legend')!;
const app = new Application(canvas, { graphicsDeviceOptions: { antialias: false } });
app.graphicsDevice.maxPixelRatio = Math.min(window.devicePixelRatio, 2);
app.setCanvasFillMode(FILLMODE_NONE);
app.setCanvasResolution(RESOLUTION_AUTO);

const camera = new Entity('Comparison camera');
camera.addComponent('camera', { clearColor: new Color(0.055, 0.066, 0.083), fov: 43 });
app.root.addChild(camera);
const up = new Vec3(0, 0, 1);
const controls = new AbortController();
const events = { signal: controls.signal };
let yaw = 0;
let pitch = 0.14;
let zoom = 1;
let loading: AbortController | undefined;
let disposeDisplayed: (() => void) | undefined;

function placeCamera() {
  const scene = scenes[scenePicker.value];
  const angle = yaw + scene.yaw;
  const distance = scene.distance * zoom * Math.max(1, stage.clientHeight / Math.max(1, stage.clientWidth));
  const horizontal = distance * Math.cos(pitch);
  const focus = new Vec3(...scene.focus);
  camera.setPosition(
    focus.x + horizontal * Math.cos(angle),
    focus.y + horizontal * Math.sin(angle),
    focus.z + distance * Math.sin(pitch),
  );
  camera.lookAt(focus, up);
  camera.camera!.nearClip = distance / 100;
  camera.camera!.farClip = distance * 35;
}

function reset() {
  yaw = 0;
  pitch = 0.14;
  zoom = 1;
  placeCamera();
}

function changeZoom(multiplier: number) {
  zoom = Math.min(4, Math.max(0.42, zoom * multiplier));
  placeCamera();
}

async function loadVariant() {
  loading?.abort();
  loading = new AbortController();
  const { signal } = loading;
  const scene = scenes[scenePicker.value];
  const variant = scene.variants[variantPicker.value];
  stage.setAttribute('aria-busy', 'true');
  status.textContent = `Loading ${variant.label}…`;
  legend.hidden = true;
  let dispose: (() => void) | undefined;
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}${variant.file}`, { signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const url = URL.createObjectURL(await response.blob());
    const asset = new Asset(variant.label, 'gsplat', { url, filename: 'comparison.sog' });
    dispose = () => {
      asset.unload();
      app.assets.remove(asset);
      URL.revokeObjectURL(url);
    };
    signal.throwIfAborted();
    app.assets.add(asset);
    await new Promise<void>((resolve, reject) => {
      const abort = () => reject(signal.reason);
      signal.addEventListener('abort', abort, { once: true });
      asset.once('load', () => {
        signal.removeEventListener('abort', abort);
        resolve();
      });
      asset.once('error', error => {
        signal.removeEventListener('abort', abort);
        reject(error);
      });
      app.assets.load(asset);
    });
    signal.throwIfAborted();
    const model = new Entity(variant.label);
    model.setLocalEulerAngles(scene.rotation, 0, 0);
    model.addComponent('gsplat', { asset });
    disposeDisplayed?.();
    app.root.addChild(model);
    const releaseAsset = dispose;
    disposeDisplayed = () => { model.destroy(); releaseAsset(); };
    dispose = undefined;
    if (variant.legend) {
      legend.replaceChildren(...variant.legend.map(part => {
        const item = document.createElement('li');
        item.style.setProperty('--part-color', `rgb(${part.color.join(' ')})`);
        item.textContent = part.name;
        return item;
      }));
      legend.hidden = false;
    }
    status.textContent = `${variant.label} ready`;
  } catch (error) {
    if (!signal.aborted) {
      status.textContent = `Unable to load ${variant.label}. Choose another version or reload to retry.`;
      console.error(error);
    }
  } finally {
    dispose?.();
    if (!signal.aborted) stage.setAttribute('aria-busy', 'false');
  }
}

function selectScene(initialVariant: string | null = null) {
  disposeDisplayed?.();
  disposeDisplayed = undefined;
  const variants = Object.entries(scenes[scenePicker.value].variants);
  variantPicker.replaceChildren(...variants.map(([key, variant]) => new Option(variant.label, key)));
  if (initialVariant && variants.some(([key]) => key === initialVariant)) {
    variantPicker.value = initialVariant;
  }
  reset();
  void loadVariant();
}

let drag: { id: number; x: number; y: number } | undefined;
canvas.addEventListener('pointerdown', event => {
  if (drag || event.button !== 0) return;
  canvas.setPointerCapture(event.pointerId);
  drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
}, events);
canvas.addEventListener('pointermove', event => {
  if (drag?.id !== event.pointerId) return;
  yaw -= (event.clientX - drag.x) * 0.007;
  pitch = Math.max(-1.2, Math.min(1.2, pitch + (event.clientY - drag.y) * 0.007));
  drag.x = event.clientX;
  drag.y = event.clientY;
  placeCamera();
}, events);
canvas.addEventListener('lostpointercapture', event => {
  if (drag?.id === event.pointerId) drag = undefined;
}, events);
canvas.addEventListener('wheel', event => {
  event.preventDefault();
  changeZoom(Math.exp(event.deltaY * 0.001));
}, { ...events, passive: false });

document.querySelectorAll<HTMLButtonElement>('[data-yaw]').forEach(button => {
  button.addEventListener('click', () => {
    yaw = Number(button.dataset.yaw) * Math.PI / 180;
    placeCamera();
  }, events);
});
document.querySelector('#reset')!.addEventListener('click', reset, events);
document.querySelector('#closer')!.addEventListener('click', () => changeZoom(0.8), events);
document.querySelector('#farther')!.addEventListener('click', () => changeZoom(1.25), events);
scenePicker.addEventListener('change', () => selectScene(), events);
variantPicker.addEventListener('change', () => void loadVariant(), events);
const observer = new ResizeObserver(() => {
  app.resizeCanvas(stage.clientWidth, stage.clientHeight);
  placeCamera();
});
observer.observe(stage);
window.addEventListener('pagehide', event => {
  if (event.persisted) return;
  loading?.abort();
  controls.abort();
  observer.disconnect();
  disposeDisplayed?.();
  app.destroy();
}, { once: true });

const parameters = new URLSearchParams(location.search);
const requestedScene = parameters.get('landmark');
if (requestedScene && Object.hasOwn(scenes, requestedScene)) scenePicker.value = requestedScene;
app.start();
selectScene(parameters.get('variant'));
