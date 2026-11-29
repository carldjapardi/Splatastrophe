import { Color, CULLFACE_NONE, Entity, Mesh, MeshInstance, StandardMaterial, Vec3 } from 'playcanvas';
import type { Application } from 'playcanvas';
import type { LandmarkMotionSpec } from './catalog';
import { coastalWave, shoreStation } from './shallowWater';

export function createLandmarkWater(app: Application, spec: LandmarkMotionSpec) {
  const water = coastalWave();
  const timeScale = 8;
  const scale = 2 * Math.max(spec.halfWidth, spec.halfDepth) / 45;
  const [bx, by, bz] = spec.base;
  const at = shoreStation / water.dx;
  const shoreBed = water.bed[at];
  const columns = 24;
  const rows = water.bed.length;
  const positions = new Float32Array(rows * columns * 3);
  const travel = new Float32Array(rows);
  const colors = new Uint8Array(rows * columns * 4);
  const indices = new Uint16Array((rows - 1)*(columns - 1)*6);
  const mesh = new Mesh(app.graphicsDevice);
  mesh.clear(true, true);
  const material = new StandardMaterial();
  material.useLighting = false;
  material.diffuse = Color.BLACK;
  material.emissive = Color.WHITE;
  material.emissiveVertexColor = true;
  material.cull = CULLFACE_NONE;
  material.update();
  const surface = new Entity('Idealized nearshore water');
  const anchor = new Vec3();
  let time = 18;
  let peakDepth = 0;
  water.advance(time);

  function draw(dt: number) {
    let count = 0, front = 0;
    for (let i = 0; i < rows; i++) {
      const h = water.depth[i], z = water.bed[i] + h;
      if (h > 0.025) {
        front = i;
        travel[i] += dt * water.discharge[i] / h;
      }
      for (let j = 0; j < columns; j++) {
        const k = i*columns + j;
        const cross = (j/(columns-1) - 0.5)*145;
        positions[3*k] = bx + scale * cross;
        positions[3*k+1] = by + scale * (i*water.dx - shoreStation);
        positions[3*k+2] = bz + scale * (z - shoreBed);
        // Surface glints show direction of travel. Only the solver sets the water height.
        const glint = 0.5 + 0.5*Math.sin(i*0.72 - travel[i]*0.36 + 1.4*Math.sin(cross*.10 + i*.15));
        const foam = Math.max(0,1-h/.38);
        colors[4*k] = 19 + 15*glint + 128*foam;
        colors[4*k+1] = 90 + 24*glint + 74*foam;
        colors[4*k+2] = 119 + 23*glint + 54*foam;
        colors[4*k+3] = 255;
        if (i && j && (h > .015 || water.depth[i-1] > .015)) {
          const a = k-columns-1, b = k-columns, c = k-1;
          indices[count++] = a; indices[count++] = b; indices[count++] = k;
          indices[count++] = a; indices[count++] = k; indices[count++] = c;
        }
      }
    }
    mesh.setPositions(positions);
    mesh.setColors32(colors);
    mesh.setIndices(indices.subarray(0,count));
    mesh.update();
    anchor.set(bx + spec.halfWidth*0.72, by + scale*(front*water.dx-shoreStation),
      bz + scale*(water.bed[front] + water.depth[front] - shoreBed));
  }
  draw(0);
  surface.addComponent('render', {meshInstances:[new MeshInstance(mesh,material)],castShadows:false,receiveShadows:false});
  app.root.addChild(surface);
  return {
    anchor,
    advance(delta: number) {
      const dt = Math.min(150-time, delta*timeScale);
      water.advance(dt);
      time += dt;
      peakDepth = Math.max(peakDepth,water.depth[at]);
      draw(dt);
      return {time,depth:water.depth[at],receding:peakDepth > .1 && water.depth[at] < 0.85*peakDepth};
    },
    dispose() { surface.destroy(); mesh.destroy(); material.destroy(); },
  };
}
