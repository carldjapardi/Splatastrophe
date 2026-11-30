import {
  Application, Asset, Color, Entity, FILLMODE_NONE, RESOLUTION_FIXED, Vec3, version,
} from 'playcanvas';
import { createLandmarkGapFill } from './gap-fill.mjs';

const status = document.querySelector('#status');
const canvas = document.querySelector('canvas');
const query = new URLSearchParams(location.search);
const width = Number(query.get('width') || 800);
const height = Number(query.get('height') || 600);
const catalog = await (await fetch('/catalog.json')).json();
const entries = Array.isArray(catalog) ? catalog : catalog.buildings;
const entry = entries.find(entry => entry.id === 'trevi-fountain');
const assetPath = query.get('asset') || entry.asset;
const run = query.get('run') || 'catalog';
const preset = { ...entry.camera, ...JSON.parse(query.get('camera') || '{}') };
const app = new Application(canvas, { graphicsDeviceOptions: { preserveDrawingBuffer: true } });
if (query.get('twoDimensional') === '1') app.scene.gsplat.twoDimensional = true;
const gl = app.graphicsDevice.gl;
const info = gl.getExtension('WEBGL_debug_renderer_info');
const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
const renderer = info && gl.getParameter(info.UNMASKED_RENDERER_WEBGL);
const vendor = info && gl.getParameter(info.UNMASKED_VENDOR_WEBGL);
const views = {
  front: { yaw: preset.yaw, zoom: 1 },
  side: { yaw: preset.yaw + Math.PI / 2, zoom: 1 },
  rear: { yaw: preset.yaw + Math.PI, zoom: 1 },
  close: { yaw: preset.yaw, zoom: .73 },
  distant: { yaw: preset.yaw, zoom: 1.8 },
};
const background = new Color(.08, .095, .125, 1);
const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));
let gap;

async function store(file, body) {
  const response = await fetch(`/out/${run}/${file}`, { method: 'POST', body });
  if (!response.ok) throw Error(`Unable to write ${file}: ${response.status}`);
}

function draw() {
  app.render();
  gl.finish();
}

function setBackground(rgb, fill) {
  gap?.dispose();
  camera.camera.clearColor = rgb;
  gap = createLandmarkGapFill(app, camera.camera, canvas);
  gap.setEnabled(fill);
}

async function capture(file) {
  draw();
  const blob = await new Promise(resolve => canvas.toBlob(resolve));
  if (!blob || !canvas.width) throw Error('Canvas capture failed');
  await store(file, blob);
}

function zoomTo(view) {
  const target = new Vec3(...preset.target);
  const up = new Vec3(0, 0, 1);
  const distance = view.zoom * preset.distance;
  const horizontal = Math.cos(preset.pitch);
  camera.setPosition(
    target.x + distance * horizontal * Math.cos(view.yaw),
    target.y + distance * horizontal * Math.sin(view.yaw),
    target.z + distance * Math.sin(preset.pitch),
  );
  camera.lookAt(target, up);
}

const camera = new Entity('Orbit camera');
camera.addComponent('camera', { clearColor: background, fov: 45, nearClip: preset.distance / 75, farClip: preset.distance * 34 });
app.root.addChild(camera);
app.setCanvasFillMode(FILLMODE_NONE);
app.setCanvasResolution(RESOLUTION_FIXED, width, height);
canvas.style.width = `${width}px`;
canvas.style.height = `${height}px`;
app.autoRender = false;

async function start() {
  const asset = new Asset('Trevi Fountain', 'gsplat', { url: new URL(assetPath, location).href });
  app.assets.add(asset);
  await new Promise((resolve, reject) => {
    asset.once('load', resolve);
    asset.once('error', reject);
    app.assets.load(asset);
  });

  const entity = new Entity('Trevi Fountain');
  entity.setLocalEulerAngles(preset.rotationX, 0, 0);
  entity.addComponent('gsplat', { asset });
  app.root.addChild(entity);
  if (!entity.gsplat.unified || !entity.gsplat.asset || canvas.width !== width || canvas.height !== height) {
    throw Error('Expected a loaded unified SOG at the selected resolution');
  }
  app.start();

  const defaultMinPixelSize = app.scene.gsplat.minPixelSize;
  const mins = (query.get('sizes') || '2,0.7,0').split(',').map(Number);
  const fills = (query.get('fills') || '0,1').split(',').map(Number);
  const timings = {};
  const gpuTimings = {};
  const pendingGpu = [];
  const pixel = new Uint8Array(4);
  const testedViews = (query.get('views') || Object.keys(views).join(',')).split(',');
  const frameSamples = Number(query.get('samples') || 3);

  for (const name of testedViews) {
    zoomTo(views[name]);
    setBackground(background, false);
    for (let warmup = 0; warmup < 5; ++warmup) {
      draw();
      await nextFrame();
    }
    for (const size of mins) {
      app.scene.gsplat.minPixelSize = size;
      for (const fill of fills) {
        const key = `${name}-size${size}-fill${fill}`;
        status.textContent = key;
        setBackground(background, !!fill);
        draw();
        timings[key] = [];
        gpuTimings[key] = [];
        for (let sample = 0; sample < frameSamples; ++sample) {
          await nextFrame();
          const begin = performance.now();
          const timerQuery = timer && gl.createQuery();
          if (timerQuery) gl.beginQuery(timer.TIME_ELAPSED_EXT, timerQuery);
          app.render();
          if (timerQuery) {
            gl.endQuery(timer.TIME_ELAPSED_EXT);
            pendingGpu.push([key, timerQuery]);
          }
          gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
          timings[key].push(performance.now() - begin);
        }
        await capture(`${key}.png`);
        for (const [label, color] of [['black', new Color(0, 0, 0, 1)], ['white', new Color(1, 1, 1, 1)]]) {
          setBackground(color, !!fill);
          await capture(`${key}-${label}.png`);
        }
      }
    }
  }

  await nextFrame();
  const disjoint = timer && gl.getParameter(timer.GPU_DISJOINT_EXT);
  for (const [key, timerQuery] of pendingGpu) {
    if (!disjoint && gl.getQueryParameter(timerQuery, gl.QUERY_RESULT_AVAILABLE)) {
      gpuTimings[key].push(gl.getQueryParameter(timerQuery, gl.QUERY_RESULT) / 1e6);
    }
    gl.deleteQuery(timerQuery);
  }
  const result = { version, renderer, vendor, userAgent: navigator.userAgent, assetPath, width, height,
    preset, defaultMinPixelSize, isUnified: entity.gsplat.unified,
    twoDimensional: app.scene.gsplat.twoDimensional, views, timings, gpuTimings, timerAvailable: !!timer, disjoint };
  await store('render.json', JSON.stringify(result, null, 2));
  status.textContent = 'Done';
}

start().catch(error => {
  status.textContent = `Error: ${error.message || error}`;
  console.error(error);
});
