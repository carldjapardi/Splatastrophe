import { Application, Asset, BoundingBox, Color, Entity, FILLMODE_NONE, Mat4, RESOLUTION_AUTO } from 'playcanvas';
import type { LandmarkEntry } from './catalog';
import { inferLandmarkMotion, mountLandmarkMotion } from './landmarkMotion';
import { createLandmarkEarthquake } from './landmarkEarthquake';
import { createCellChunkTexture, createChunkPoseTexture, loadClumpIdTexture } from './quakeTexture';
import { createLandmarkQuakeSim } from './landmarkQuakeSim';
import { profileForLandmark } from './landmarkQuakeProfile';
import { createSandCastleQuakeSim, sandCastlePoseWidth } from './sandCastleQuakeSim';
import { createStructuralQuakeSim, loadStructuralLayout, structuralStrength } from './structuralQuakeSim';
import { createLandmarkHazards } from './landmarkHazards';
import { createLandmarkGapFill } from './landmarkGapFill';
import { bindLandmarkCamera } from './landmarkCamera';
import { mountStructuralReplayControls } from './structuralReplayControls';
import { landmarkMetersPerUnit } from './landmarkScale';
import { createEarthquakeGround } from './earthquakeGround';
import { currentMagnitude, scenarioPga } from './quakeProxy';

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
  // Giant Oski and the giant cat are staged for the Campanile only for now; other landmarks hide their tabs.
  for (const value of ['oski', 'cat']) {
    const tab = document.querySelector<HTMLInputElement>(`input[name="simulation"][value="${value}"]`);
    if (!tab) continue;
    const available = entry.id === 'sather-tower';
    tab.closest('label')!.hidden = !available;
    if (!available && tab.checked) {
      const quakeTab = document.querySelector<HTMLInputElement>('input[name="simulation"][value="earthquake"]')!;
      quakeTab.checked = true;
      quakeTab.dispatchEvent(new Event('change'));
    }
  }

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
    const sandCastle = entry.fixture === 'static-sog' && entry.physics?.kind === 'sand-clumps';
    const structural = entry.physics?.kind === 'structural-parts' ? entry.physics : null;
    // Use the visual AABB, not a padded catalog motion box (Westmount).
    const extents = {
      halfWidth: Math.max(worldBounds.halfExtents.x, .001),
      halfDepth: Math.max(worldBounds.halfExtents.y, .001),
      height,
    };
    const profile = profileForLandmark(entry.id, entry.name, extents);
    const physics = sandCastle
      ? await createSandCastleQuakeSim()
      : structural
        ? await createStructuralQuakeSim(await loadStructuralLayout(structural.layout, signal), { base: motion.base })
      : await createLandmarkQuakeSim({
          halfWidth: profile.halfWidth,
          halfDepth: profile.halfDepth,
          height: profile.height,
          cells: profile.cells,
          group: profile.group,
          material: profile.material,
        });
    const poseTexture = createChunkPoseTexture(app.graphicsDevice,
      sandCastle ? sandCastlePoseWidth : structural ? Math.max(physics.layout.chunks.length, 1) : undefined);
    const clumpIds = (sandCastle || structural) && entry.physics?.splatIds
      ? await loadClumpIdTexture(app.graphicsDevice, entry.physics.splatIds, signal)
      : null;
    const fractureTimes = !sandCastle && !structural && 'cellToChunk' in physics.layout
      ? createCellChunkTexture(app.graphicsDevice, physics.layout.cellToChunk, physics.layout.cells)
      : null;
    if (fractureTimes) landmark.gsplat!.setParameter('uQuakeBreaks', fractureTimes);
    const earthquake = createLandmarkEarthquake(landmark.gsplat!, resource.aabb, preset.rotationX, motion, {
      rubble: false, bridge: false, physics, poseTexture, clumpIds: clumpIds?.texture ?? null,
      grainScatter: sandCastle,
      // WebGL sorts on the CPU from resource.centers, so feed it the moved centers.
      // WebGPU's GPU sort already reads the moved work buffer.
      sortCenters: !app.graphicsDevice.isWebGPU && 'centers' in resource && resource.centers
        ? {
          resource: resource as { centers: Float32Array | null; centersVersion: number }, node: landmark, ids: clumpIds?.ids ?? null,
          createWorker: () => new Worker(new URL('./quakeSortWorker.ts', import.meta.url), { type: 'module' }),
        }
        : null,
    });
    const hazards = createLandmarkHazards(app, camera.camera!, landmark.gsplat!,
      'centers' in resource ? resource.centers : null,
      preset.rotationX, motion, earthquake, options, false,
      undefined,
      (cell) => physics.releaseForCell(cell), landmarkMetersPerUnit(entry.id, earthquake.height));
    const groundTop = 'groundTop' in physics.layout ? physics.layout.groundTop : 0;
    const groundHeight = 'height' in physics.layout ? physics.layout.height : height;
    const rupture = createEarthquakeGround(app, {
      base: [motion.base[0], motion.base[1], motion.base[2] + groundTop],
      halfWidth: Math.max(extents.halfWidth, groundHeight * .34),
      halfDepth: Math.max(extents.halfDepth, groundHeight * .34),
      height: groundHeight,
      motionScale: 'groundMotionScale' in physics ? physics.groundMotionScale : groundHeight,
      strength: structuralStrength(), pga: scenarioPga(), magnitude: currentMagnitude(),
      background: camera.camera!.clearColor, sand: sandCastle,
    });
    const earthquakeMotion = {
      ...hazards.motion,
      start() { hazards.motion.start(); rupture.update(0); },
      update(time: number) { hazards.motion.update(time); rupture.update(physics.time); },
      reset() { hazards.motion.reset(); rupture.reset(); },
    };
    const controller = mountLandmarkMotion(app, landmark, camera.camera!, motion, options, earthquakeMotion);
    disposeMotion = () => {
      hazards.dispose(); controller.dispose(); earthquake.dispose(); fractureTimes?.destroy(); poseTexture.destroy();
      rupture.dispose(); clumpIds?.texture.destroy(); physics.dispose();
    };
    const navigation = bindLandmarkCamera(camera, canvas, preset, motion, earthquake.height, bridge, earthquake.followBridge, options);
    hazards.bind(controller.reset, (plan, groundTop) => navigation.frameOski(plan.faceX, plan.height, groundTop),
      (scale, groundTop) => navigation.frameWater(scale, groundTop),
      (plan, groundTop) => navigation.frameCat(.35 * plan.origin[0], plan.size, groundTop));
    const cameraFollow = app.on('update', navigation.update);
    disposeCamera = () => { cameraFollow.off(); navigation.dispose(); };

    const tension = document.querySelector<HTMLButtonElement>('#landmark-tension')!;
    const gapToggle = document.querySelector<HTMLButtonElement>('#landmark-gap-fill')!;
    const legend = document.querySelector<HTMLElement>('#landmark-tension-legend')!;
    legend.querySelector('p')!.textContent = 'Blue to red shows joint stress up to the assumed break threshold.';
    const responseHint = sandCastle ? 'Sand clumps crumble under shear and tension.'
      : structural ? 'Modeled members separate when their assumed connections fail.'
        : 'A rigid-body model shows how assumed material strengths affect breakup.';
    document.querySelector('#landmark-earthquake-hint')!.textContent =
      `${responseHint} The ground trace illustrates a fault crossing the site. Its offset is visual.`;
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
