import { Application, Asset, BoundingBox, Color, Entity, FILLMODE_NONE, Mat4, RESOLUTION_AUTO } from 'playcanvas';
import type { LandmarkEntry } from './catalog';
import { inferLandmarkMotion, mountLandmarkMotion } from './landmarkMotion';
import { createLandmarkEarthquake } from './landmarkEarthquake';
import { loadWestmountFragments } from './westmountFragments';
import { createCellChunkTexture, createChunkPoseTexture, createQuakeTexture, loadClumpIdTexture } from './quakeTexture';
import { createLandmarkQuakeSim } from './landmarkQuakeSim';
import { createSandCastleQuakeSim, sandCastlePoseWidth } from './sandCastleQuakeSim';
import { createLandmarkHazards } from './landmarkHazards';
import { createLandmarkGapFill } from './landmarkGapFill';
import { bindLandmarkCamera } from './landmarkCamera';
import { mountStructuralReplayControls } from './structuralReplayControls';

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
  let disposeReplay: (() => void) | undefined;
  const dispose = () => {
    controls.abort();
    observer?.disconnect();
    disposeReplay?.();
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
    // The authored fracture map is in the Westmount SOG's unrotated, Z-up coordinates.
    let fragments: Awaited<ReturnType<typeof loadWestmountFragments>> | undefined;
    if (entry.id === 'westmount-city-hall' && preset.rotationX === 0) {
      try {
        fragments = await loadWestmountFragments(app.graphicsDevice, landmark.gsplat!, source, motion,
          Math.max(.001, resource.aabb.getMax().z-motion.base[2]), signal);
      } catch (error) {
        signal.throwIfAborted();
        console.warn('Using the standard earthquake groups for this asset.', error);
      }
    }
    const bridge = entry.id === 'golden-gate-bridge';
    if (bridge) app.scene.gsplat.minPixelSize = .7; // Hangers remain visible in the full-span view.
    const worldBounds = new BoundingBox();
    worldBounds.setFromTransformedAabb(resource.aabb, new Mat4().setFromEulerAngles(preset.rotationX, 0, 0));
    const height = Math.max(.001, worldBounds.getMax().z - motion.base[2]);
    const sandCastle = entry.fixture === 'static-sog' && entry.physics?.kind === 'sand-clumps';
    const physics = sandCastle
      ? await createSandCastleQuakeSim()
      : !bridge && !fragments
        ? await createLandmarkQuakeSim({ halfWidth: motion.halfWidth, halfDepth: motion.halfDepth, height })
        : null;
    const poseTexture = physics
      ? createChunkPoseTexture(app.graphicsDevice, sandCastle ? sandCastlePoseWidth : undefined)
      : null;
    const clumpIds = sandCastle && entry.physics?.splatIds
      ? await loadClumpIdTexture(app.graphicsDevice, entry.physics.splatIds, signal)
      : null;
    const fractureTimes = sandCastle
      ? null
      : physics && 'cellToChunk' in physics.layout
        ? createCellChunkTexture(app.graphicsDevice, physics.layout.cellToChunk)
        : createQuakeTexture(app.graphicsDevice);
    if (fractureTimes) landmark.gsplat!.setParameter('uQuakeBreaks', fractureTimes);
    const earthquake = createLandmarkEarthquake(landmark.gsplat!, resource.aabb, preset.rotationX, motion, {
      rubble: !!fragments, bridge, physics, poseTexture, clumpIds: clumpIds?.texture ?? null,
    });
    const hazards = createLandmarkHazards(app, camera.camera!, landmark.gsplat!,
      'centers' in resource ? resource.centers : null,
      preset.rotationX, motion, earthquake, options, bridge, fragments?.releaseForSplat,
      physics ? (cell) => physics.releaseForCell(cell) : undefined);
    const controller = mountLandmarkMotion(app, landmark, camera.camera!, motion, options, hazards.motion);
    hazards.bind(controller.reset);
    disposeMotion = () => {
      hazards.dispose(); controller.dispose(); fractureTimes?.destroy(); poseTexture?.destroy();
      clumpIds?.texture.destroy(); physics?.dispose(); fragments?.dispose();
    };
    const navigation = bindLandmarkCamera(camera, canvas, preset, motion, earthquake.height, bridge, earthquake.followBridge, options);
    const cameraFollow = app.on('update', navigation.update);
    disposeCamera = () => { cameraFollow.off(); navigation.dispose(); };

    const tension = document.querySelector<HTMLButtonElement>('#landmark-tension')!;
    const gapToggle = document.querySelector<HTMLButtonElement>('#landmark-gap-fill')!;
    const legend = document.querySelector<HTMLElement>('#landmark-tension-legend')!;
    legend.querySelector('p')!.textContent = bridge ? 'Blue to red shows relative bending in this illustrative span model.' : 'Blue to red shows joint stress up to the assumed break threshold.';
    document.querySelector('#landmark-earthquake-hint')!.textContent = bridge
      ? 'The span sways under milder shaking. The strongest demo settings can drop a section of roadway.'
      : sandCastle
        ? 'Earthquake shakes the beach under thousands of weak sand clumps. They crumble under shear and tension instead of breaking into large masonry blocks.'
        : 'Earthquake shakes the ground under a rigid-body model. Gravity always acts. Joints break from strain, moment, or loss of support. Material strength is assumed.';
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

    if (entry.structuralReplay) {
      const host = document.querySelector<HTMLElement>('#earthquake-simulation')!;
      const simulation = document.querySelector<HTMLElement>('#landmark-motion')!;
      const loadStatus = document.querySelector<HTMLElement>('#load-status')!;
      let landmarkStatus: string | null = null;
      const source = new URL(`${import.meta.env.BASE_URL}${entry.structuralReplay}`, document.baseURI);
      const replay = mountStructuralReplayControls(app, host, source, {
        enter() {
          controller.reset();
          landmark.enabled = false;
          gapFill.setEnabled(false);
          gapToggle.disabled = true;
          simulation.dataset.replayActive = 'true';
          landmarkStatus = loadStatus.textContent;
          loadStatus.textContent = 'Ready · Blender structural replay';
        },
        leave() {
          landmark.enabled = true;
          gapFill.setEnabled(gapToggle.getAttribute('aria-pressed') === 'true');
          gapToggle.disabled = false;
          delete simulation.dataset.replayActive;
          if (loadStatus.dataset.state === 'ready') loadStatus.textContent = landmarkStatus;
        },
      });
      disposeReplay = replay.dispose;
      document.querySelector('#landmark-recording')!.addEventListener('click', replay.exit, { ...options, capture: true });
      document.querySelectorAll<HTMLInputElement>('input[name="simulation"]:not([value="earthquake"])').forEach(tab => {
        tab.addEventListener('change', () => { if (tab.checked) replay.exit(); }, options);
      });
    }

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
