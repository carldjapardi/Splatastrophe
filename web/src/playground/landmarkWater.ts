import { createCoastalSpray } from './coastalSpray';
import { CoastalFoam } from './coastalFoam';
import debrisShader from './waterDebris.glsl?raw';
import { InundationDamage, exposureRows, heightBands, resistanceBands } from './inundationDamage';
import { ADDRESS_CLAMP_TO_EDGE, FILTER_NEAREST, PIXELFORMAT_RGBA32F, Texture, BLEND_NORMAL, CULLFACE_NONE, Entity, Mesh, MeshInstance, SEMANTIC_POSITION, SEMANTIC_TEXCOORD0, SEMANTIC_TEXCOORD1, SEMANTIC_TEXCOORD2, ShaderMaterial, Vec3 } from 'playcanvas';
import vertexGLSL from './coastalSurface.vert?raw';
import fragmentGLSL from './coastalSurface.frag?raw';
import type { Application, GSplatComponent } from 'playcanvas';
import type { LandmarkMotionSpec } from './catalog';
import { coastalWave, shoreStation } from './shallowWater';
import type { WaterColumn } from './floodPhysics';

/**
 * Water column on the transect at a landmark-relative inland offset `y`
 * (scene units from the motion base), linearly interpolated between cells.
 */
export function sampleTransect(water: { depth: ArrayLike<number>; discharge: ArrayLike<number>; dx: number }, scale: number, y: number): WaterColumn {
  const at = (shoreStation + y / scale) / water.dx;
  const n = water.depth.length;
  if (!Number.isFinite(at)) return { depth: 0, velocity: 0 };
  const i = Math.max(0, Math.min(n - 2, Math.floor(at)));
  const t = Math.max(0, Math.min(1, at - i));
  const depth = water.depth[i] + t * (water.depth[i + 1] - water.depth[i]);
  const discharge = water.discharge[i] + t * (water.discharge[i + 1] - water.discharge[i]);
  return { depth, velocity: depth > 0.045 ? discharge / depth : 0 };
}

/**
 * `physics`: the landmark's Rapier assembly carries the flood (floodPhysics.ts),
 * so the illustrative debris shader stays off and the earthquake pose shader moves the splats.
 */
export function createLandmarkWater(app: Application, spec: LandmarkMotionSpec, amplitude: number, bridge: boolean, splats: GSplatComponent, rotation: number, physics = false) {
  const water = coastalWave(amplitude);
  const timeScale = 8;
  const scale = bridge ? 1 / 2000 : 2 * Math.max(spec.halfWidth, spec.halfDepth) / 45;
  const damage = new InundationDamage();
  const releaseMap = bridge || physics ? undefined : new Texture(app.graphicsDevice, {
    name: 'Wet fragment release times', width: heightBands*resistanceBands, height: exposureRows,
    format: PIXELFORMAT_RGBA32F, mipmaps: false, minFilter: FILTER_NEAREST, magFilter: FILTER_NEAREST,
    addressU: ADDRESS_CLAMP_TO_EDGE, addressV: ADDRESS_CLAMP_TO_EDGE,
  });
  const tilt = rotation*Math.PI/180, halfDepth = spec.halfDepth/scale;
  const pose = new Float32Array([Math.sin(tilt),Math.cos(tilt),halfDepth,0]);
  function uploadDamage() {
    if (!releaseMap) return;
    const data = releaseMap.lock() as Float32Array;
    damage.releases.forEach((t,i) => data[4*i] = t);
    releaseMap.unlock();
    damage.changed = false;
  }
  if (releaseMap) {
    uploadDamage();
    splats.setParameter('uFloodRelease',releaseMap);
    splats.setParameter('uFloodOrigin',new Float32Array([...spec.base,scale]));
    splats.setParameter('uFloodPose',pose);
    splats.setWorkBufferModifier({glsl:debrisShader});
  }
  const [bx, by, bz] = spec.base;
  const at = shoreStation / water.dx;
  const shoreBed = water.bed[at];
  const halfWidth = bridge ? 1350 : 74;
  const spray = createCoastalSpray(app,spec,scale,halfWidth);
  const columns = 65;
  const rows = water.bed.length;
  const foam = new CoastalFoam(rows);
  const positions = new Float32Array(rows * columns * 3);
  const coordinates = new Float32Array(rows * columns * 2);
  const hydraulics = new Float32Array(coordinates.length);
  const aeration = new Float32Array(coordinates.length);
  const indices = new Uint16Array((rows - 1)*(columns - 1)*6);
  const mesh = new Mesh(app.graphicsDevice);
  mesh.clear(true, true);
  const material = new ShaderMaterial({
    uniqueName: 'Coastal runup', vertexGLSL, fragmentGLSL,
    attributes: {vertex_position: SEMANTIC_POSITION, vertex_texCoord0: SEMANTIC_TEXCOORD0,
      vertex_texCoord1: SEMANTIC_TEXCOORD1, vertex_texCoord2: SEMANTIC_TEXCOORD2},
  });
  material.blendType = BLEND_NORMAL;
  material.depthWrite = true;
  material.cull = CULLFACE_NONE;
  material.setParameter('halfCoastWidth',halfWidth);
  material.setParameter('footprint',new Float32Array([spec.halfWidth/scale,spec.halfDepth/scale]));
  material.setParameter('shoreline', shoreStation);
  material.update();
  const surface = new Entity('Idealized nearshore water');
  const anchor = new Vec3();
  let time = 18;
  let peakDepth = 0;
  water.advance(time);

  function draw() {
    let count = 0, front = 0;
    for (let i = 0; i < rows; i++) {
      const h = water.depth[i], z = water.bed[i] + h;
      const speed = h > .045 ? water.discharge[i] / h : 0;
      const station = i * water.dx;
      const breaking = foam.breaking[i];
      if (h > 0.025) {
        front = i;
      }
      for (let j = 0; j < columns; j++) {
        const k = i*columns + j;
        const cross = (j/(columns-1) - 0.5)*2*halfWidth;
        positions[3*k] = bx + scale * cross;
        const crossWave = Math.sin(cross*.073 + .8*Math.sin(cross*.032)) + .5*Math.cos(cross*.143);
        positions[3*k+1] = by + scale * (station - shoreStation + crossWave * (1.2 + 1.2 * breaking));
        const chop = Math.min(.16 * h, .07 + .065 * Math.abs(speed));
        const surfaceRipple = .53 * Math.sin(.34 * cross + .58 * station - .95 * time + crossWave)
          + .29 * Math.sin(-.52 * cross + .28 * station - 1.32 * time)
          + .18 * Math.sin(.21 * cross - .65 * station + .83 * time);
        positions[3*k+2] = bz + scale * (z - shoreBed + chop*surfaceRipple);
        coordinates[2*k] = cross;
        coordinates[2*k+1] = station;
        hydraulics[2*k] = h;
        hydraulics[2*k+1] = speed;
        aeration[2*k] = foam.coverage[i];
        aeration[2*k+1] = breaking;
        if (i && j && (h > .015 || water.depth[i-1] > .015)) {
          const a = k-columns-1, b = k-columns, c = k-1;
          indices[count++] = a; indices[count++] = b; indices[count++] = k;
          indices[count++] = a; indices[count++] = k; indices[count++] = c;
        }
      }
    }
    const leading=Math.max(0,front-1);
    const frontVelocity=water.depth[leading]>.025 ? water.discharge[leading]/water.depth[leading] : 0;
    const contactVelocity=water.depth[at]>.025 ? water.discharge[at]/water.depth[at] : 0;
    spray.update(leading*water.dx-shoreStation,water.bed[leading]+water.depth[leading]-shoreBed,
      frontVelocity,time,water.depth[at],bridge ? 0 : contactVelocity);
    mesh.setPositions(positions);
    mesh.setUvs(0,coordinates);
    mesh.setUvs(1,hydraulics);
    mesh.setUvs(2,aeration);
    material.setParameter('waterTime', time);
    mesh.setIndices(indices.subarray(0,count));
    mesh.update();
    anchor.set(bx + spec.halfWidth*0.72, by + scale*(front*water.dx-shoreStation),
      bz + scale*(water.bed[front] + water.depth[front] - shoreBed));
  }
  draw();
  surface.addComponent('render', {meshInstances:[new MeshInstance(mesh,material)],castShadows:false,receiveShadows:false});
  app.root.addChild(surface);
  return {
    anchor,
    scale,
    timeScale,
    get time() { return time; },
    /** Depth and inland velocity at a landmark-relative y (scene units). */
    field(y: number) { return sampleTransect(water, scale, y); },
    advance(delta: number) {
      const dt = Math.min(150-time, delta*timeScale);
      // Sample contact with bounded timesteps even when playback drops frames.
      let remaining=dt;
      while (remaining > 1e-7) {
        const step=Math.min(.2,remaining);
        water.advance(step);
          foam.advance(water,step);
        time+=step;
        remaining-=step;
        if (releaseMap) for (let row=0;row<exposureRows;row++) {
          const y=halfDepth*(2*(row+.5)/exposureRows-1);
          const i=Math.max(0,Math.min(rows-1,Math.round((shoreStation+y)/water.dx)));
          damage.advance(row,water.depth[i],water.discharge[i],time,step);
        }
      }
      if (damage.changed) uploadDamage();
      pose[3]=time;
      if (releaseMap) splats.setParameter('uFloodPose',pose);
      peakDepth = Math.max(peakDepth,water.depth[at]);
      draw();
      return {time,damaged:damage.count>0,depth:water.depth[at],discharge:water.discharge[at],scale,receding:peakDepth > .1 && water.depth[at] < 0.85*peakDepth};
    },
    dispose() { if (releaseMap) { splats.setWorkBufferModifier(null); releaseMap.destroy(); } spray.dispose(); surface.destroy(); mesh.destroy(); material.destroy(); },
  };
}
