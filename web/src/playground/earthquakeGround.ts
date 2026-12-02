import { CULLFACE_NONE, Entity, Mesh, MeshInstance, SEMANTIC_POSITION, ShaderMaterial } from 'playcanvas';
import type { Application, Color } from 'playcanvas';
import { ground, shakingWindow } from './quakeProxy';

const vertexGLSL = `
attribute vec3 vertex_position;
uniform mat4 matrix_model;
uniform mat4 matrix_viewProjection;
varying vec2 plaza;
void main() {
    plaza = vertex_position.xy;
    gl_Position = matrix_viewProjection * matrix_model * vec4(vertex_position, 1.0);
}
`;

const fragmentGLSL = `
uniform vec3 background;
uniform vec2 surfaceScale;
uniform vec3 surfaceColor;
uniform float damage;
varying vec2 plaza;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float trace(float station) {
    float i = floor(station);
    return mix(hash(vec2(i, 3.0)), hash(vec2(i + 1.0, 3.0)), fract(station));
}

void main() {
    // The trace intersects the foundation origin and emerges on opposite sides.
    float x = plaza.x;
    float line = .42 * x + .18 * (trace(5.2 * x) - trace(0.0));
    float dist = plaza.y - line;
    float growth = max(0.0, damage * 3.4 - abs(x));
    float gap = min(.042, .072 * growth) * (.64 + .36 * trace(8.3 * x));
    float branch = abs(dist - .64 * (x - .83));
    float branchSpan = step(.81, x) * (1.0 - smoothstep(1.85, 2.22, x));
    float aa = max(.002, fwidth(dist));
    vec2 shifted = plaza + vec2(.095, .031) * damage * step(0.0, dist) * smoothstep(0.0, .35, growth);

    // Staggered stone courses and restrained aggregate detail.
    vec2 tile = shifted * surfaceScale * vec2(5.5, 3.2);
    tile.y += .5 * mod(floor(tile.x), 2.0);
    vec2 cell = fract(tile);
    vec2 edge = min(cell, 1.0 - cell);
    vec2 tileAA = fwidth(tile);
    float joint = 1.0 - smoothstep(.014, .014 + tileAA.x, edge.x) * smoothstep(.016, .016 + tileAA.y, edge.y);
    float grain = hash(floor(shifted * surfaceScale * 150.0));
    vec3 stone = surfaceColor + (.058 * hash(floor(tile)) + .035 * grain - .045);
    stone *= 1.0 - .26 * joint;
    float contact = length(shifted);
    stone *= mix(.58, 1.0, smoothstep(.57, 1.28, contact));

    float broken = smoothstep(0.0, .28, growth) * (1.0 - smoothstep(gap, gap + aa, abs(dist)));
    broken = max(broken, branchSpan * smoothstep(.63, .87, damage) * (1.0 - smoothstep(.014, .014 + aa, branch)));
    float lip = smoothstep(0.0, .31, growth) * (1.0 - smoothstep(.011, .011 + aa, abs(dist - gap - .013)));
    stone += vec3(.15, .13, .10) * lip;
    vec3 fissure = mix(vec3(.039, .033, .029), vec3(.131, .100, .076), step(.0, dist) * (.6 + .4 * grain));
    stone = mix(stone, fissure, broken);
    float fade = 1.0 - smoothstep(.51, 1.0, length(plaza / 3.3));
    gl_FragColor = vec4(mix(background, stone, fade), 1.0);
}
`;

/** Illustrative surface rupture with a shared visual trace and no fault loads on the foundation. */
export function createEarthquakeGround(app: Application, options: {
  base: readonly [number, number, number];
  halfWidth: number;
  halfDepth: number;
  height: number;
  motionScale: number;
  strength: number;
  pga: number;
  magnitude: number;
  background: Color;
  sand: boolean;
}) {
  const { base, halfWidth, halfDepth, height, motionScale, strength, pga, magnitude, background, sand } = options;
  const extent = 3.3;
  const mesh = new Mesh(app.graphicsDevice);
  mesh.setPositions([
    -extent, -extent, 0, extent, -extent, 0,
    extent, extent, 0, -extent, extent, 0,
  ]);
  mesh.setIndices([0, 1, 2, 0, 2, 3]);
  mesh.update();
  const material = new ShaderMaterial({
    uniqueName: 'Earthquake ground rupture', vertexGLSL, fragmentGLSL,
    attributes: { vertex_position: SEMANTIC_POSITION },
  });
  material.cull = CULLFACE_NONE;
  material.setParameter('background', new Float32Array([background.r, background.g, background.b]));
  const reference = Math.min(halfWidth, halfDepth);
  material.setParameter('surfaceScale', new Float32Array([halfWidth / reference, halfDepth / reference]));
  material.setParameter('surfaceColor', new Float32Array(sand ? [.36, .30, .22] : [.31, .30, .27]));
  material.setParameter('damage', 0);
  material.update();
  const plaza = new Entity('Illustrative earthquake ground rupture');
  plaza.addComponent('render', {
    meshInstances: [new MeshInstance(mesh, material)], castShadows: false, receiveShadows: false,
  });
  plaza.enabled = false;
  plaza.setLocalScale(halfWidth, halfDepth, 1);
  app.root.addChild(plaza);

  const window = shakingWindow(strength);
  // The onset and offset are authored. We do not infer surface rupture from PGA.
  const severity = Math.max(0, Math.min(1, (magnitude - 5) / 6 + pga / 1.5));
  return {
    update(time: number) {
      const [x, y] = ground(time, strength);
      const progress = Math.max(0, Math.min(1, (time / window - .21) / .46));
      material.setParameter('damage', severity * progress);
      plaza.setPosition(base[0] + x * motionScale, base[1] + y * motionScale, base[2] - .0015 * height);
      plaza.enabled = true;
    },
    reset() { plaza.enabled = false; },
    dispose() { plaza.destroy(); mesh.destroy(); material.destroy(); },
  };
}
