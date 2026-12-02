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
uniform vec4 bore;
uniform vec4 impact;
uniform float contactDepth;
varying vec2 shape;
varying float density;
varying vec2 particleSeed;
void main() {
    vec3 seed=vertex_position;
    vec2 corner=vertex_texCoord0;
    bool isImpact=seed.z>.74;
    float speed=isImpact ? impact.w : bore.z;
    float power=smoothstep(1.2,5.,abs(speed));
    float life=fract(bore.w*(.54+.78*seed.y)+seed.x*84.);
    float x=(2.*seed.x-1.)*(isImpact ? impact.y : impact.x);
    float eddy=sin(x*.073+.8*sin(x*.032))+.5*cos(x*.143);
    float y=isImpact ? -sign(speed)*impact.z : bore.x+eddy*2.+(seed.y-.45)*.8;
    float waterHeight=isImpact ? contactDepth : bore.y;
    float cluster=.56+.44*sin(x*.126-.54*bore.w+eddy);
    float energy=min(.85,speed*speed/(2.*9.81)*.18);
    float reach=(.12+.88*seed.y*seed.y)*energy;
    if(isImpact) reach=min(reach,contactDepth*.65);
    float lift=4.*life*(1.-life)*reach;
    float drift=speed*(isImpact ? -.12 : .3);
    vec3 center=sprayOrigin.xyz+sprayOrigin.w*vec3(x+.2*sin(seed.y*62.)*life,y+life*drift,waterHeight+lift);
    vec3 tangent=vec3(.2*sin(seed.y*62.),drift,4.*(1.-2.*life)*reach);
    vec2 projected=vec2(dot(tangent,matrix_viewInverse[0].xyz),dot(tangent,matrix_viewInverse[1].xyz));
    vec2 axis=projected/max(length(projected),.001);
    if(length(projected)<.001) axis=vec2(0.,1.);
    vec2 side=vec2(-axis.y,axis.x);
    float width=(.018+.045*seed.y)*power;
    float lengthwise=(.06+.16*seed.y)*power;
    vec2 billboard=side*corner.x*width+axis*corner.y*lengthwise;
    center+=(matrix_viewInverse[0].xyz*billboard.x+matrix_viewInverse[1].xyz*billboard.y)*sprayOrigin.w;
    gl_Position=matrix_viewProjection*vec4(center,1.);
    shape=corner;
    particleSeed=seed.xy;
    density=power*pow(sin(life*3.14159),.8)*(.16+.27*seed.x)*cluster;
    if(isImpact && contactDepth<.12) density=0.;
}`;
const fragmentGLSL = `
precision highp float;
varying vec2 shape;
varying float density;
varying vec2 particleSeed;
void main() {
    float taper=1.-smoothstep(.15,1.,abs(shape.y));
    float edge=1.-smoothstep(.15,.8,abs(shape.x)/max(.2,taper));
    float grain=fract(sin(dot(floor((shape+1.)*7.)+particleSeed*91.,vec2(12.9898,78.233)))*43758.5453);
    float alpha=density*edge*taper*(.5+.5*grain);
    if(alpha<.012) discard;
    gl_FragColor=vec4(.70,.76,.80,alpha);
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
