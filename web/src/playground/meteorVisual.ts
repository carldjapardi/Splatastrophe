/**
 * PlayCanvas overlay for the meteor: an emissive orange fireball, a soft
 * additive halo, a short trail, a local omni light, an impact flash,
 * and a brief dust puff. Splat lighting is applied separately through
 * uMeteorLight / uMeteorFlash on the earthquake work-buffer shader.
 */
import { BLEND_ADDITIVE, Color, CULLFACE_NONE, Entity, StandardMaterial } from 'playcanvas';
import type { Application } from 'playcanvas';
import {
  METEOR_CORE,
  METEOR_ORANGE,
  meteorFlash,
  meteorLampIntensity,
  meteorPosition,
  meteorShaderIntensity,
  type MeteorFlight,
} from './meteorStrike';

export interface MeteorVisualOptions {
  /** Landmark motion base, world meters (z up). */
  base: readonly [number, number, number];
}

export function createMeteorVisual(app: Application, options: MeteorVisualOptions) {
  const [bx, by, bz] = options.base;
  const root = new Entity('Meteor strike');
  root.enabled = false;
  app.root.addChild(root);

  const bodyMat = lit(false, METEOR_CORE, 1, 7);
  const haloMat = lit(false, METEOR_ORANGE, 0.4, 4, true);
  const trailMat = lit(false, [1, 0.55, 0.16], 0.26, 3.2, true);
  const dustMat = lit(false, [0.62, 0.42, 0.22], 0.55, 0.5, true);

  const body = sphere('Meteor', bodyMat, 1);
  const halo = sphere('Meteor halo', haloMat, 2.4);
  root.addChild(body);
  root.addChild(halo);

  const trail: Entity[] = [];
  for (let i = 0; i < 14; i++) {
    const bead = sphere(`Meteor trail ${i}`, trailMat, 0.55);
    bead.enabled = false;
    root.addChild(bead);
    trail.push(bead);
  }

  const dust: { entity: Entity; vx: number; vy: number; vz: number; born: number }[] = [];
  for (let i = 0; i < 48; i++) {
    const grain = sphere(`Meteor dust ${i}`, dustMat, 0.18);
    grain.enabled = false;
    root.addChild(grain);
    dust.push({ entity: grain, vx: 0, vy: 0, vz: 0, born: -1 });
  }

  const lamp = new Entity('Meteor light');
  lamp.addComponent('light', {
    type: 'omni',
    color: new Color(METEOR_ORANGE[0], METEOR_ORANGE[1], METEOR_ORANGE[2]),
    intensity: 0,
    range: 5,
    castShadows: false,
  });
  root.addChild(lamp);

  const light = new Float32Array(4);
  const trailPath: [number, number, number][] = [];
  let flight: MeteorFlight | null = null;
  let dustSpawned = false;
  let radius = 0.2;
  let range = 8;

  function world(p: readonly [number, number, number]): [number, number, number] {
    return [bx + p[0], by + p[1], bz + p[2]];
  }

  function place(entity: Entity, p: readonly [number, number, number], scale: number) {
    const [x, y, z] = world(p);
    entity.setLocalPosition(x, y, z);
    entity.setLocalScale(scale, scale, scale);
  }

  function start(next: MeteorFlight) {
    flight = next;
    radius = next.radius;
    range = Math.max(5 * next.radius, 0.55 * Math.max(next.com[2], next.standoff * 0.22));
    if (lamp.light) lamp.light.range = range;
    trailPath.length = 0;
    dustSpawned = false;
    for (const bead of trail) bead.enabled = false;
    for (const grain of dust) {
      grain.entity.enabled = false;
      grain.born = -1;
    }
    root.enabled = true;
    update(0);
  }

  function spawnDust(origin: readonly [number, number, number], time: number) {
    if (dustSpawned) return;
    dustSpawned = true;
    for (let i = 0; i < dust.length; i++) {
      const seed = Math.sin((i + 1) * 12.9898) * 43758.5453;
      const u = seed - Math.floor(seed);
      const v = Math.sin((i + 1) * 78.233) * 43758.5453;
      const w = v - Math.floor(v);
      const theta = 2 * Math.PI * u;
      const phi = Math.acos(2 * w - 1);
      const speed = (0.35 + 1.15 * (1 - u)) * Math.max(2.4 * radius, 0.2);
      const grain = dust[i];
      grain.vx = speed * Math.sin(phi) * Math.cos(theta);
      grain.vy = speed * Math.sin(phi) * Math.sin(theta);
      grain.vz = Math.abs(speed * Math.cos(phi)) * 0.85 + 0.15 * speed;
      grain.born = time;
      place(grain.entity, origin, radius * (0.18 + 0.4 * u));
      grain.entity.enabled = true;
    }
  }

  function updateDust(time: number) {
    for (const grain of dust) {
      if (grain.born < 0) continue;
      const age = time - grain.born;
      if (age > 1.8) {
        grain.entity.enabled = false;
        continue;
      }
      const dt = 1 / 30;
      grain.vz -= 4.6 * dt;
      const pos = grain.entity.getLocalPosition();
      let nz = pos.z + grain.vz * dt;
      if (nz < bz) {
        nz = bz;
        grain.vz = 0;
        grain.vx *= 0.7;
        grain.vy *= 0.7;
      }
      grain.entity.setLocalPosition(pos.x + grain.vx * dt, pos.y + grain.vy * dt, nz);
      const fade = Math.max(0, 1 - age / 1.8);
      const s = radius * (0.18 + 0.25 * fade);
      grain.entity.setLocalScale(s, s, s);
    }
  }

  function update(time: number) {
    if (!flight || !root.enabled) {
      light[0] = light[1] = light[2] = light[3] = 0;
      return { light, flash: 0, impacted: false };
    }
    const sample = meteorPosition(flight, time);
    const flash = meteorFlash(time, flight.impactTime);
    const size = radius * (0.9 + 0.35 * sample.glow);
    body.enabled = sample.visible;
    halo.enabled = sample.visible;
    if (sample.visible) {
      place(body, sample.position, size * 2);
      place(halo, sample.position, size * 5.5);
    }
    if (sample.visible) {
      const w = world(sample.position);
      if (!trailPath.length || Math.hypot(w[0] - trailPath[0][0], w[1] - trailPath[0][1], w[2] - trailPath[0][2]) > radius * 0.7) {
        trailPath.unshift(w);
        if (trailPath.length > trail.length) trailPath.pop();
      }
    }
    for (let i = 0; i < trail.length; i++) {
      const point = trailPath[i];
      const bead = trail[i];
      if (!point || !sample.visible && i > 2) {
        bead.enabled = false;
        continue;
      }
      bead.enabled = true;
      bead.setLocalPosition(point[0], point[1], point[2]);
      const fade = 1 - i / trail.length;
      const s = size * (0.85 * fade + 0.15);
      bead.setLocalScale(s, s, s);
    }
    if (sample.impacted) spawnDust(sample.position, time);
    updateDust(time);

    const [lx, ly, lz] = world(sample.position);
    lamp.setLocalPosition(lx, ly, lz);
    if (lamp.light) lamp.light.intensity = meteorLampIntensity(sample.glow, flash);
    light[0] = lx;
    light[1] = ly;
    light[2] = lz;
    light[3] = meteorShaderIntensity(sample.glow, flash);
    return { light, flash, impacted: sample.impacted };
  }

  function reset() {
    flight = null;
    root.enabled = false;
    trailPath.length = 0;
    dustSpawned = false;
    if (lamp.light) lamp.light.intensity = 0;
    light[0] = light[1] = light[2] = light[3] = 0;
    for (const bead of trail) bead.enabled = false;
    for (const grain of dust) {
      grain.entity.enabled = false;
      grain.born = -1;
    }
  }

  function dispose() {
    reset();
    root.destroy();
    bodyMat.destroy();
    haloMat.destroy();
    trailMat.destroy();
    dustMat.destroy();
  }

  return { start, update, reset, dispose, light };
}

function sphere(name: string, material: StandardMaterial, scale: number) {
  const entity = new Entity(name);
  entity.addComponent('render', {
    type: 'sphere',
    material,
    castShadows: false,
    receiveShadows: false,
  });
  entity.setLocalScale(scale, scale, scale);
  return entity;
}

function lit(useLighting: boolean, emissive: number[], opacity: number, intensity: number, additive = false) {
  const material = new StandardMaterial();
  material.useLighting = useLighting;
  material.diffuse.set(0, 0, 0);
  material.emissive.set(emissive[0], emissive[1], emissive[2]);
  material.emissiveIntensity = intensity;
  material.opacity = opacity;
  material.blendType = additive ? BLEND_ADDITIVE : material.blendType;
  material.depthWrite = !additive;
  material.cull = CULLFACE_NONE;
  material.update();
  return material;
}
