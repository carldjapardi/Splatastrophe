import { Application, Asset, BoundingBox, Color, Entity, FILLMODE_NONE, Mat4, RESOLUTION_AUTO } from 'playcanvas';
import type { LandmarkEntry } from './catalog';
import { inferLandmarkMotion, mountLandmarkMotion } from './landmarkMotion';
import { createLandmarkEarthquake } from './landmarkEarthquake';
import { createCellChunkTexture, createChunkPoseTexture } from './quakeTexture';
import { createLandmarkQuakeSim } from './landmarkQuakeSim';
import { profileForLandmark } from './landmarkQuakeProfile';
import { createLandmarkHazards } from './landmarkHazards';
import { createLandmarkGapFill } from './landmarkGapFill';
import { bindLandmarkCamera } from './landmarkCamera';

export async function mountLandmark(entry: LandmarkEntry, signal: AbortSignal) {
  const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
  const stage = canvas.parentElement!;
  const controls = new AbortController();
  const app = new Application(canvas);
  let objectUrl: string | undefined;
  let observer: ResizeObserver | undefined;
  let disposeMotion: (() => void) | undefined;
  let disposeAppearance: (() => void) | undefined;
  let disposeCamera: (() => void) | undefined;
  const dispose = () => {
    controls.abort();
    observer?.disconnect();
    disposeMotion?.();
    disposeAppearance?.();
    disposeCamera?.();
    app.destroy();
    canvas.style.removeProperty('width');
    canvas.style.removeProperty('height');
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  };

  try {
    const response = await fetch(`${import.meta.env.BASE_URL}${entry.asset}`, { signal });
    if (!response.ok) throw new Error(`${entry.name} download failed (HTTP ${response.status})`);
    const source = await response.blob();
    objectUrl = URL.createObjectURL(source);
    signal.throwIfAborted();

    const preset = entry.camera;
    const camera = new Entity('Orbit camera');
    camera.addComponent('camera', { clearColor: new Color(.08, .095, .125), nearClip: preset.distance / 75, farClip: preset.distance * 34 });
    app.root.addChild(camera);
    app.graphicsDevice.maxPixelRatio = Math.min(window.devicePixelRatio, 2);
    app.setCanvasFillMode(FILLMODE_NONE);
    app.setCanvasResolution(RESOLUTION_AUTO);

    const filename = entry.asset.slice(entry.asset.lastIndexOf('/') + 1);
    const asset = new Asset(entry.name, 'gsplat', { url: objectUrl, filename });
    app.assets.add(asset);
    await new Promise<void>((resolve, reject) => {
      const abort = () => reject(signal.reason);
      signal.addEventListener('abort', abort, { once: true, signal: controls.signal });
      asset.once('load', () => { signal.removeEventListener('abort', abort); resolve(); });
      asset.once('error', reject);
      app.assets.load(asset);
    });
    signal.throwIfAborted();
    const landmark = new Entity(entry.name);
    landmark.setLocalEulerAngles(preset.rotationX, 0, 0);
    landmark.addComponent('gsplat', { asset });
    const options = { signal: controls.signal };
    const resource = asset.resource;
    if (!resource) throw new Error(`${entry.name} loaded without a Gaussian splat resource`);
    const motion = entry.motion ?? inferLandmarkMotion(resource.aabb, preset.rotationX);
    const bridge = entry.id === 'golden-gate-bridge' || entry.id === 'brooklyn-bridge';
    if (entry.id === 'golden-gate-bridge') app.scene.gsplat.minPixelSize = .7; // Hangers remain visible in the full-span view.
    const worldBounds = new BoundingBox();
    worldBounds.setFromTransformedAabb(resource.aabb, new Mat4().setFromEulerAngles(preset.rotationX, 0, 0));
    const height = Math.max(.001, worldBounds.getMax().z - motion.base[2]);
    // Use the visual AABB, not a padded catalog motion box (Westmount).
    const extents = {
      halfWidth: Math.max(worldBounds.halfExtents.x, .001),
      halfDepth: Math.max(worldBounds.halfExtents.y, .001),
      height,
    };
    const profile = profileForLandmark(entry.id, entry.name, extents);
    const physics = await createLandmarkQuakeSim({
      halfWidth: profile.halfWidth,
      halfDepth: profile.halfDepth,
      height: profile.height,
      cells: profile.cells,
      group: profile.group,
      material: profile.material,
    });
    const poseTexture = createChunkPoseTexture(app.graphicsDevice);
    const fractureTimes = createCellChunkTexture(app.graphicsDevice, physics.layout.cellToChunk, physics.layout.cells);
    landmark.gsplat!.setParameter('uQuakeBreaks', fractureTimes);
    const earthquake = createLandmarkEarthquake(landmark.gsplat!, resource.aabb, preset.rotationX, motion, {
      rubble: false, bridge: false, physics, poseTexture,
    });
    const hazards = createLandmarkHazards(app, camera.camera!, landmark.gsplat!,
      'centers' in resource ? resource.centers : null,
      preset.rotationX, motion, earthquake, options, false,
      undefined,
      (cell) => physics.releaseForCell(cell));
    const controller = mountLandmarkMotion(app, landmark, camera.camera!, motion, options, hazards.motion);
    hazards.bind(controller.reset);
    disposeMotion = () => {
      hazards.dispose(); controller.dispose(); fractureTimes.destroy(); poseTexture.destroy();
      physics.dispose();
    };
    const navigation = bindLandmarkCamera(camera, canvas, preset, motion, earthquake.height, bridge, earthquake.followBridge, options);
    const cameraFollow = app.on('update', navigation.update);
    disposeCamera = () => { cameraFollow.off(); navigation.dispose(); };

    const tension = document.querySelector<HTMLButtonElement>('#landmark-tension')!;
    const gapToggle = document.querySelector<HTMLButtonElement>('#landmark-gap-fill')!;
    const legend = document.querySelector<HTMLElement>('#landmark-tension-legend')!;
    legend.querySelector('p')!.textContent = 'Blue to red shows joint stress up to the assumed break threshold.';
    document.querySelector('#landmark-earthquake-hint')!.textContent =
      'Earthquake shakes the ground under a rigid-body model. Gravity always acts. Joints break from strain, moment, or loss of support. Material strength is assumed.';
    const gapFill = createLandmarkGapFill(app, camera.camera!, canvas);
    function setTension(enabled: boolean) {
      tension.setAttribute('aria-pressed', String(enabled));
      legend.hidden = !enabled;
      earthquake.setTensionView(enabled);
    }
    function setGapFill(enabled: boolean) {
      gapFill.setEnabled(enabled);
      gapToggle.setAttribute('aria-pressed', String(enabled));
    }
    disposeAppearance = () => {
      gapFill.dispose();
      tension.setAttribute('aria-pressed', 'false');
      legend.hidden = true;
      gapToggle.setAttribute('aria-pressed', 'false');
    };
    setTension(false);
    setGapFill(entry.id === 'westmount-city-hall');
    tension.addEventListener('click', () => setTension(tension.getAttribute('aria-pressed') !== 'true'), options);
    gapToggle.addEventListener('click', () => setGapFill(gapToggle.getAttribute('aria-pressed') !== 'true'), options);

    const resize = () => {
      app.resizeCanvas(stage.clientWidth, stage.clientHeight);
      navigation.place();
    };
    observer = new ResizeObserver(resize);
    observer.observe(stage);
    resize();
    app.start();
    document.body.dataset.ready = '1';
    return { dispose };
  } catch (error) {
    dispose();
    throw error;
  }
}
