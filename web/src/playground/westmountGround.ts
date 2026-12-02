import { CULLFACE_NONE, Entity, Mesh, MeshInstance, SEMANTIC_POSITION, ShaderMaterial } from 'playcanvas';
import type { Application, Color } from 'playcanvas';
import { ground, scenarioPga, shakingWindow } from './quakeProxy';
import { structuralStrength } from './structuralQuakeSim';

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
uniform vec2 extent;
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
    // Authored line in front of the building footprint, with a shorter branch into the paving.
    float y = plaza.y;
    float line = 2.68 + .18 * y + .47 * (trace(3.4 * y) - .5);
    float dist = plaza.x - line;
    float growth = max(0.0, damage * 6.4 - abs(y + .72));
    float gap = min(.068, .068 * growth) * (.62 + .38 * trace(6.1 * y));
    float branch = abs(y - .54 * (plaza.x - 2.8) - .22 * (trace(4.4 * plaza.x) - .5));
    float branchSpan = step(2.77, plaza.x) * (1.0 - smoothstep(3.7, 4.3, plaza.x));
    float aa = max(.004, fwidth(dist));
    vec2 shifted = plaza + vec2(.065, -.12) * damage * step(0.0, dist) * smoothstep(0.0, .65, growth);

    // Staggered stone courses and restrained aggregate detail.
    vec2 tile = shifted * vec2(2.12, 1.22);
    tile.y += .5 * mod(floor(tile.x), 2.0);
    vec2 cell = fract(tile);
    vec2 edge = min(cell, 1.0 - cell);
    vec2 tileAA = fwidth(tile);
    float joint = 1.0 - smoothstep(.014, .014 + tileAA.x, edge.x) * smoothstep(.016, .016 + tileAA.y, edge.y);
    float grain = hash(floor(shifted * 77.0));
    vec3 stone = vec3(.309, .300, .273) + (.058 * hash(floor(tile)) + .035 * grain - .045);
    stone *= 1.0 - .26 * joint;
    float contact = length((plaza - vec2(.13, .0)) / vec2(1.65, 3.5));
    stone *= mix(.57, 1.0, smoothstep(.63, 1.44, contact));

    float broken = smoothstep(0.0, .55, growth) * (1.0 - smoothstep(gap, gap + aa, abs(dist)));
    broken = max(broken, branchSpan * smoothstep(.58, .82, damage) * (1.0 - smoothstep(.026, .026 + aa, branch)));
    float lip = smoothstep(0.0, .6, growth) * (1.0 - smoothstep(.017, .017 + aa, abs(dist - gap - .018)));
    stone += vec3(.15, .13, .10) * lip;
    stone = mix(stone, vec3(.053, .047, .043), broken);
    float fade = 1.0 - smoothstep(.62, 1.0, length(plaza / extent));
    gl_FragColor = vec4(mix(background, stone, fade), 1.0);
}
`;

/** An illustrative paved apron. It shares the structural ground motion and is purely visual. */
export function createWestmountGround(app: Application, base: readonly [number, number, number],
  groundTop: number, height: number, background: Color) {
  const [halfWidth, halfDepth] = [9.4, 9.0];
  const mesh = new Mesh(app.graphicsDevice);
  mesh.setPositions([
    -halfWidth, -halfDepth, 0, halfWidth, -halfDepth, 0,
    halfWidth, halfDepth, 0, -halfWidth, halfDepth, 0,
  ]);
  mesh.setIndices([0, 1, 2, 0, 2, 3]);
  mesh.update();
  const material = new ShaderMaterial({
    uniqueName: 'Westmount paving', vertexGLSL, fragmentGLSL,
    attributes: { vertex_position: SEMANTIC_POSITION },
  });
  material.cull = CULLFACE_NONE;
  material.setParameter('background', new Float32Array([background.r, background.g, background.b]));
  material.setParameter('extent', new Float32Array([halfWidth, halfDepth]));
  material.setParameter('damage', 0);
  material.update();
  const plaza = new Entity('Illustrative earthquake paving');
  plaza.addComponent('render', {
    meshInstances: [new MeshInstance(mesh, material)], castShadows: false, receiveShadows: false,
  });
  plaza.enabled = false;
  app.root.addChild(plaza);

  const strength = structuralStrength();
  const window = shakingWindow(strength);
  // Artistic threshold for visible paving damage, expressed in the same scenario's local PGA.
  const severity = Math.max(0, Math.min(1, (scenarioPga() - .18) / .32));
  return {
    update(time: number) {
      const [x, y] = ground(time, strength);
      const progress = Math.max(0, Math.min(1, (time / window - .21) / .46));
      material.setParameter('damage', severity * progress);
      plaza.setPosition(base[0] + x * height, base[1] + y * height, base[2] + groundTop - .003);
      plaza.enabled = true;
    },
    reset() { plaza.enabled = false; },
    dispose() { plaza.destroy(); mesh.destroy(); material.destroy(); },
  };
}
