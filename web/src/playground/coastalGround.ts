import { CULLFACE_NONE, Entity, Mesh, MeshInstance, SEMANTIC_POSITION, SEMANTIC_TEXCOORD0, SEMANTIC_TEXCOORD1, ShaderMaterial } from 'playcanvas';
import type { Application } from 'playcanvas';
import vertexGLSL from './coastalGround.vert?raw';
import fragmentGLSL from './coastalGround.frag?raw';

export function createCoastalGround(app: Application, options: {
  base: readonly [number, number, number];
  scale: number;
  halfWidth: number;
  bed: Float64Array;
  dx: number;
  shoreline: number;
}): { update(depth: ArrayLike<number>): void; dispose(): void } {
  const { base, scale, halfWidth, bed, dx, shoreline } = options;
  const rows = bed.length, columns = 17;
  const at = Math.max(0, Math.min(rows - 1, shoreline / dx));
  const lower = Math.floor(at), upper = Math.min(rows - 1, lower + 1);
  const shoreBed = bed[lower] + (bed[upper] - bed[lower]) * (at - lower);
  const positions = new Float32Array(rows * columns * 3);
  const coordinates = new Float32Array(rows * columns * 2);
  const shading = new Float32Array(rows * columns * 2);
  const artisticWetness = new Float32Array(rows);
  const indices = new Uint16Array((rows - 1) * (columns - 1) * 6);
  let index = 0;
  for (let i = 0; i < rows; i++) {
    const station = i * dx;
    artisticWetness[i] = bed[i] < 0 ? 1 : 0;
    for (let j = 0; j < columns; j++) {
      const k = i * columns + j;
      const cross = (2 * j / (columns - 1) - 1) * halfWidth;
      positions[3 * k] = base[0] + cross * scale;
      positions[3 * k + 1] = base[1] + (station - shoreline) * scale;
      positions[3 * k + 2] = base[2] + (bed[i] - shoreBed) * scale;
      coordinates[2 * k] = cross;
      coordinates[2 * k + 1] = station;
      shading[2 * k] = artisticWetness[i];
      shading[2 * k + 1] = bed[i];
      if (i && j) {
        const a = k - columns - 1, b = k - columns, c = k - 1;
        indices[index++] = a; indices[index++] = b; indices[index++] = k;
        indices[index++] = a; indices[index++] = k; indices[index++] = c;
      }
    }
  }
  const mesh = new Mesh(app.graphicsDevice);
  mesh.clear(true, false);
  mesh.setPositions(positions);
  mesh.setUvs(0, coordinates);
  mesh.setUvs(1, shading);
  mesh.setIndices(indices);
  mesh.update();
  const material = new ShaderMaterial({
    uniqueName: 'Illustrative coastal ground', vertexGLSL, fragmentGLSL,
    attributes: { vertex_position: SEMANTIC_POSITION, vertex_texCoord0: SEMANTIC_TEXCOORD0,
      vertex_texCoord1: SEMANTIC_TEXCOORD1 },
  });
  material.cull = CULLFACE_NONE;
  material.setParameter('coastalDomain', new Float32Array([halfWidth, (rows - 1) * dx, shoreline]));
  const camera = app.root.findComponents('camera')[0];
  const background = camera?.clearColor;
  material.setParameter('groundBackground', new Float32Array(background
    ? [background.r, background.g, background.b] : [.08, .095, .125]));
  material.update();
  const ground = new Entity('Illustrative coastal bed');
  ground.addComponent('render', {
    meshInstances: [new MeshInstance(mesh, material)], castShadows: false, receiveShadows: false,
  });
  app.root.addChild(ground);
  let lastUpdate = performance.now();
  return {
    update(depth) {
      const now = performance.now();
      const dt = Math.min(.1, Math.max(0, (now - lastUpdate) / 1000));
      lastUpdate = now;
      const drying = Math.exp(-dt / 16);
      for (let i = 0; i < rows; i++) {
        const wet = Math.max(0, Math.min(1, (depth[i] - .005) / .055));
        artisticWetness[i] = Math.max(wet, artisticWetness[i] * drying);
        for (let j = 0; j < columns; j++) shading[2 * (i * columns + j)] = artisticWetness[i];
      }
      mesh.setUvs(1, shading);
      mesh.update();
    },
    dispose() {
      ground.destroy();
      mesh.destroy();
      material.destroy();
    },
  };
}
