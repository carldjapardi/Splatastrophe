import { Color, Entity, Mesh, MeshInstance, StandardMaterial, calculateNormals } from 'playcanvas';
import type { Application } from 'playcanvas';

type View = 'exterior' | 'cutaway';
type Geometry = {
  file: string;
  vertices: number;
  indices: number;
  offsets: Record<'triangles' | 'weights' | 'rgba' | 'base', number>;
};
export type ReplayCase = {
  id: 'mw8' | 'overload';
  title: string;
  file: string;
  fps: number;
  frames: number;
  pgaG: number;
  stepMeters: number;
  markers: { time: number; kind: string }[];
};
type Alignment = { originInMeters: [number, number]; yawRadians: number; heightMeters: number };
type Manifest = {
  version: number;
  nodes: number;
  roofNodes: number[];
  assets: Record<View, Geometry>;
  cases: ReplayCase[];
  alignment: Alignment;
};
type Track = ReturnType<typeof decodeMotion>;

export function decodeMotion(bytes: ArrayBuffer, nodeCount: number, scenario: ReplayCase) {
  const size = nodeCount * 3;
  if (bytes.byteLength !== size * (4 + scenario.frames * 2)) throw new Error('Invalid replay motion size.');
  return {
    scenario,
    rest: new Float32Array(bytes, 0, size),
    deltas: new Int16Array(bytes, size * 4),
  };
}

export function applyMotion(track: Track, frame: number, positions: Float32Array) {
  const { rest, deltas, scenario } = track;
  const offset = frame * rest.length;
  for (let i = 0; i < rest.length; i++) positions[i] = rest[i] + scenario.stepMeters * deltas[offset + i];
}

export function alignReplay(entity: Entity, { originInMeters: [x, y], yawRadians, heightMeters }: Alignment) {
  const cos = Math.cos(yawRadians);
  const sin = Math.sin(yawRadians);
  entity.setLocalPosition((cos * x - sin * y) / heightMeters, (sin * x + cos * y) / heightMeters, 0);
  entity.setLocalEulerAngles(0, 0, yawRadians * 180 / Math.PI);
  entity.setLocalScale(1 / heightMeters, 1 / heightMeters, 1 / heightMeters);
}

function validate(manifest: Manifest) {
  const alignment = manifest.alignment;
  if (manifest.version !== 1 || !Number.isSafeInteger(manifest.nodes) || manifest.nodes < 8
    || !manifest.roofNodes?.length || manifest.roofNodes.some(i => !Number.isInteger(i) || i < 0 || i >= manifest.nodes)
    || !alignment || alignment.originInMeters?.length !== 2 || alignment.heightMeters <= 0
    || ![...alignment.originInMeters, alignment.yawRadians, alignment.heightMeters].every(Number.isFinite)
    || manifest.cases?.length !== 2 || !(['mw8', 'overload'] as const).every(id => manifest.cases.some(item => item.id === id))
    || manifest.cases.some(item => !(item.fps > 0) || !Number.isFinite(item.fps) || !(item.stepMeters > 0)
      || !Number.isFinite(item.stepMeters) || !Number.isSafeInteger(item.frames) || item.frames < 2)
    || !manifest.assets?.exterior || !manifest.assets?.cutaway) {
    throw new Error('Invalid structural replay manifest.');
  }
}

async function fetchFile(url: URL, signal: AbortSignal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`Could not load ${url.pathname.split('/').pop()} (HTTP ${response.status}).`);
  return response;
}

async function fetchBinary(file: string, source: URL, signal: AbortSignal) {
  if (!/^[a-z0-9-]+\.bin(?:\.gz)?$/.test(file)) throw new Error('Invalid replay file name.');
  const bytes = await (await fetchFile(new URL(file, source), signal)).arrayBuffer();
  // Static hosts may transport-decompress these files automatically.
  const signature = new Uint8Array(bytes, 0, Math.min(2, bytes.byteLength));
  if (file.endsWith('.gz') && signature[0] === 0x1f && signature[1] === 0x8b) {
    return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  }
  return bytes;
}

async function loadSurface(app: Application, geometry: Geometry, nodeCount: number, source: URL, signal: AbortSignal) {
  const bytes = await fetchBinary(geometry.file, source, signal);
  const { offsets, vertices, indices: indexCount } = geometry;
  if (!Number.isSafeInteger(vertices) || vertices < 3 || !Number.isSafeInteger(indexCount) || indexCount < 3
    || indexCount % 3 !== 0 || offsets.triangles !== 0 || offsets.weights !== indexCount * 4
    || offsets.rgba !== offsets.weights + vertices * 32 || offsets.base !== offsets.rgba + vertices * 4
    || bytes.byteLength !== offsets.base + vertices * 2) throw new Error('Invalid replay surface size.');

  const indices = new Uint32Array(bytes, 0, indexCount);
  const weights = new Float32Array(bytes, offsets.weights, vertices * 8);
  const rgba = new Uint8Array(bytes, offsets.rgba, vertices * 4);
  const base = new Uint16Array(bytes, offsets.base, vertices);
  if (indices.some(index => index >= vertices) || base.some(node => node + 7 >= nodeCount)) {
    throw new Error('Invalid replay vertex binding.');
  }
  signal.throwIfAborted();
  const positions = new Float32Array(vertices * 3);
  const mesh = new Mesh(app.graphicsDevice);
  let initialized = false;
  return {
    mesh,
    update(nodes: Float32Array) {
      for (let i = 0; i < vertices; i++) {
        let x = 0, y = 0, z = 0;
        const start = base[i] * 3;
        for (let k = 0; k < 8; k++) {
          const weight = weights[i * 8 + k];
          const j = start + k * 3;
          x += weight * nodes[j];
          y += weight * nodes[j + 1];
          z += weight * nodes[j + 2];
        }
        const at = i * 3;
        positions[at] = x;
        positions[at + 1] = y;
        positions[at + 2] = z;
      }
      mesh.setPositions(positions);
      mesh.setNormals(calculateNormals(positions, indices));
      if (!initialized) {
        mesh.setColors32(rgba);
        mesh.setIndices(indices);
        initialized = true;
      }
      mesh.update();
    },
  };
}

export async function loadStructuralReplay(app: Application, url: URL, signal: AbortSignal) {
  const manifest: Manifest = await (await fetchFile(url, signal)).json();
  validate(manifest);
  signal.throwIfAborted();

  const root = new Entity('Clock Tower structural replay');
  root.enabled = false;
  alignReplay(root, manifest.alignment);
  app.root.addChild(root);

  const light = new Entity('Structural replay daylight');
  light.addComponent('light', { type: 'directional', color: new Color(1, .92, .82), intensity: 1.32 });
  light.setLocalEulerAngles(43, 0, -35);
  root.addChild(light);
  const originalAmbient = app.scene.ambientLight.clone();
  const material = new StandardMaterial();
  material.diffuseVertexColor = true;
  material.gloss = .14;
  material.update();

  const tracks = new Map<ReplayCase['id'], Track>();
  const surfaces = new Map<View, { entity: Entity; surface: Awaited<ReturnType<typeof loadSurface>> }>();
  const positions = new Float32Array(manifest.nodes * 3);
  let activeTrack: Track | undefined;
  let activeView: View = 'exterior';
  let currentFrame = -1;
  let time = 0;
  let disposed = false;

  function sample(seconds: number, force = false) {
    time = seconds;
    const visual = surfaces.get(activeView);
    if (!visual || !activeTrack) return;
    const { scenario } = activeTrack;
    const frame = Math.max(0, Math.min(scenario.frames - 1, Math.round(seconds * scenario.fps)));
    if (currentFrame !== frame || force) {
      applyMotion(activeTrack, frame, positions);
      visual.surface.update(positions);
      if (!visual.entity.render) {
        const instance = new MeshInstance(visual.surface.mesh, material, visual.entity);
        visual.entity.addComponent('render', { meshInstances: [instance] });
      }
      currentFrame = frame;
    }
    return manifest.roofNodes.reduce((sum, index) => sum + positions[index * 3 + 2], 0) / manifest.roofNodes.length;
  }

  function show(visible: boolean) {
    if (disposed || root.enabled === visible) return;
    root.enabled = visible;
    app.scene.ambientLight = visible ? new Color(.67, .72, .77) : originalAmbient;
  }

  return {
    cases: manifest.cases,
    sample,
    show,
    async setCase(id: ReplayCase['id'], request: AbortSignal) {
      let track = tracks.get(id);
      if (!track) {
        const scenario = manifest.cases.find(item => item.id === id);
        if (!scenario) throw new Error('Unknown structural replay scenario.');
        const bytes = await fetchBinary(scenario.file, url, request);
        request.throwIfAborted();
        if (disposed) return;
        track = decodeMotion(bytes, manifest.nodes, scenario);
        tracks.set(id, track);
      }
      request.throwIfAborted();
      if (disposed) return;
      activeTrack = track;
      sample(0, true);
      return (track.scenario.frames - 1) / track.scenario.fps;
    },
    async setView(view: View, request: AbortSignal) {
      if (!surfaces.has(view)) {
        const surface = await loadSurface(app, manifest.assets[view], manifest.nodes, url, request);
        if (disposed) {
          surface.mesh.destroy();
          return;
        }
        const entity = new Entity(view);
        entity.enabled = false;
        root.addChild(entity);
        surfaces.set(view, { entity, surface });
      }
      request.throwIfAborted();
      if (disposed) return;
      for (const [key, visual] of surfaces) visual.entity.enabled = key === view;
      activeView = view;
      sample(time, true);
    },
    dispose() {
      if (disposed) return;
      show(false);
      disposed = true;
      for (const { entity, surface } of surfaces.values()) {
        if (entity.render) entity.destroy();
        else surface.mesh.destroy();
      }
      root.destroy();
      material.destroy();
      surfaces.clear();
      tracks.clear();
    },
  };
}
