import {
  BLEND_NORMAL, CULLFACE_NONE, Entity, Mesh, MeshInstance, SEMANTIC_POSITION,
  SEMANTIC_TEXCOORD0, ShaderMaterial,
} from 'playcanvas';
import type { Application } from 'playcanvas';
import type { LandmarkMotionSpec } from './catalog';

const vertexGLSL = `
attribute vec3 vertex_position;
attribute vec2 vertex_texCoord0;
uniform mat4 matrix_viewProjection;
uniform mat4 matrix_viewInverse;
uniform vec4 sprayOrigin;
uniform vec4 bore; // shore-relative station, surface height, front velocity, solver time
uniform vec4 impact; // alongshore width, building half-width, half-depth, station velocity
uniform float contactDepth;
varying vec2 shape;
varying float density;
void main() {
    vec3 seed=vertex_position;
    vec2 corner=vertex_texCoord0;
    bool isImpact=seed.z>.74;
    float speed=isImpact ? impact.w : bore.z;
    float power=smoothstep(.55,3.7,abs(speed));
    float life=fract(bore.w*(.54+.78*seed.y)+seed.x*84.);
    float x=(2.*seed.x-1.)*(isImpact ? impact.y : impact.x);
    float eddy=sin(x*.073+.8*sin(x*.032))+.5*cos(x*.143);
    float y=isImpact ? -impact.z : bore.x+eddy*2.+(seed.y-.45)*.8;
    float waterHeight=isImpact ? contactDepth : bore.y;
    float cluster=.56+.44*sin(x*.126-.54*bore.w+eddy);
    float reach=(.15+1.8*seed.y*seed.y)*power;
    float lift=4.*life*(1.-life)*reach;
    vec3 center=sprayOrigin.xyz+sprayOrigin.w*vec3(x+.3*sin(seed.y*62.)*life,y+life*speed*.42,waterHeight+lift);
    float radius=(.08+.51*seed.y*seed.y)*(.78+life)*power*sprayOrigin.w;
    center+=(matrix_viewInverse[0].xyz*corner.x+matrix_viewInverse[1].xyz*corner.y)*radius;
    gl_Position=matrix_viewProjection*vec4(center,1.);
    shape=corner;
    density=power*pow(sin(life*3.14159),.65)*(.31+.46*seed.x)*cluster;
    if(isImpact && contactDepth<.12) density=0.;
}`;
const fragmentGLSL = `
precision highp float;
varying vec2 shape;
varying float density;
void main() {
    float d=dot(shape,shape);
    float alpha=density*(1.-smoothstep(.06,1.,d));
    if(alpha<.035) discard;
    gl_FragColor=vec4(.80,.86,.84,alpha);
}`;

export function createCoastalSpray(app: Application,spec: LandmarkMotionSpec,scale: number,halfWidth: number) {
  const seeds: number[]=[], corners: number[]=[], indices: number[]=[];
  let state=765423;
  const random=() => { state=(Math.imul(state,1664525)+1013904223)>>>0; return state/4294967296; };
  for(let i=0;i<1100;i++) {
    const seed=[random(),random(),random()];
    for(const [x,y] of [[-1,-1],[1,-1],[1,1],[-1,1]]) { seeds.push(...seed); corners.push(x,y); }
    const k=i*4;
    indices.push(k,k+1,k+2,k,k+2,k+3);
  }
  const mesh=new Mesh(app.graphicsDevice);
  mesh.setPositions(seeds); mesh.setUvs(0,corners); mesh.setIndices(indices); mesh.update();
  const material=new ShaderMaterial({uniqueName:'Tsunami bore spray',vertexGLSL,fragmentGLSL,
    attributes:{vertex_position:SEMANTIC_POSITION,vertex_texCoord0:SEMANTIC_TEXCOORD0}});
  material.cull=CULLFACE_NONE; material.blendType=BLEND_NORMAL; material.depthWrite=false;
  material.setParameter('sprayOrigin',new Float32Array([...spec.base,scale]));
  const bore=new Float32Array(4);
  const impact=new Float32Array([halfWidth,spec.halfWidth/scale,spec.halfDepth/scale,0]);
  const instance=new MeshInstance(mesh,material);
  instance.cull=false;
  instance.drawOrder=2;
  const entity=new Entity('Aerated inundation front');
  entity.addComponent('render',{meshInstances:[instance],castShadows:false,receiveShadows:false});
  app.root.addChild(entity);
  return {
    update(station: number, surface: number, velocity: number, time: number, depth: number, contactVelocity: number) {
      bore.set([station,surface,velocity,time]); impact[3]=contactVelocity;
      material.setParameter('bore',bore); material.setParameter('impact',impact);
      material.setParameter('contactDepth',depth);
    },
    dispose() {entity.destroy();mesh.destroy();material.destroy();},
  };
}
