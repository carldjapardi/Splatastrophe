import { Mat4, Vec3 } from 'playcanvas';
import type { CameraComponent } from 'playcanvas';
import type { LandmarkMotionSpec } from './catalog';

import { fiberStrain, proxyCell, proxyScenario } from './quakeProxy';

export interface Note { title: string; body: string; source: string; url: string; }
export function createGuide(camera: CameraComponent, centers: Float32Array | null, rotation: number,
  spec: LandmarkMotionSpec, height: number, options: AddEventListenerOptions, releaseForSplat?: (id: number) => {time: number; supportLost: boolean},
  releaseForCell?: (cell: number) => {time: number; supportLost: boolean}) {
  const overlay = document.querySelector<HTMLElement>('#hazard-guide')!;
  const card = overlay.querySelector<HTMLElement>('.guide-card')!;
  const toggle = overlay.querySelector<HTMLButtonElement>('button')!;
  const content = overlay.querySelector<HTMLElement>('#guide-content')!;
  const heading = content.querySelector('h2')!, body = content.querySelector('p')!;
  const output = content.querySelector('output')!, link = content.querySelector('a')!;
  const line = overlay.querySelector<HTMLElement>('.guide-leader')!;
  const point = overlay.querySelector<HTMLElement>('.guide-point')!;
  const screen = new Vec3();
  const points: Vec3[] = [];
  const orient = new Mat4().setFromEulerAngles(rotation,0,0);
  let stride = 3;
  if (centers) {
    stride = 3*Math.max(1,Math.floor(centers.length/3/512));
    for (let i=0; i+2<centers.length; i+=stride) {
      points.push(orient.transformPoint(new Vec3(centers[i],centers[i+1],centers[i+2])));
    }
  }
  const surface = points.map((point, index) => {
    const x = (point.x-spec.base[0])/spec.halfWidth;
    const y = (point.y-spec.base[1])/spec.halfDepth;
    const z = (point.z-spec.base[2])/height;
    const cell = proxyCell(x,y,z);
    const release = releaseForSplat?.(index * stride / 3) ?? {
      time: proxyScenario().release[cell], supportLost: !!proxyScenario().supportLost[cell],
    };
    return {point, x, y, z, cell, release};
  }).filter(p => p.z > .045 && p.z <= 1);
  toggle.addEventListener('click', () => {
    content.hidden = !content.hidden;
    toggle.setAttribute('aria-expanded', String(!content.hidden));
    if (content.hidden) line.hidden = point.hidden = true;
  }, options);
  return {
    fracture(time: number) {
      const model = proxyScenario();
      const frame = model.frames[Math.min(model.frames.length-1,Math.floor(model.hz*time))];
      let nearest: typeof surface[number] | undefined, closest = Infinity;
      let hottest: typeof nearest, maximum = 0;
      for (const p of surface) {
        const release = releaseForCell?.(p.cell) ?? p.release;
        const difference = time-release.time;
        if (difference >= 0 && difference < closest) { nearest=p; closest=difference; }
        if (difference >= 0) continue;
        const strain = fiberStrain(p.x,p.y,p.z,frame[2],frame[3]);
        if (strain > maximum) { hottest=p; maximum=strain; }
      }
      if (nearest && closest < .18) {
        const phase = (releaseForCell?.(nearest.cell) ?? nearest.release).supportLost ? 'support' : 'fracture';
        return {point:nearest.point, phase} as const;
      }
      if (hottest && maximum > .001) return {point:hottest.point,phase:'strain'} as const;
      return undefined;
    },
    sample(relativeHeight: number, xBias: number) {
      const target = new Vec3(...spec.base);
      target.z += relativeHeight*height;
      target.x += xBias*spec.halfWidth;
      let best = target, minScore = Infinity;
      for (const p of points) {
        const score = ((p.z-target.z)/height)**2*4 + ((p.x-target.x)/spec.halfWidth)**2
          + .12*((p.y-target.y)/spec.halfDepth)**2;
        if (score < minScore) { minScore=score; best=p; }
      }
      return best;
    },
    show(note: Note, metric: string) {
      if (overlay.hidden) {
        content.hidden=false; toggle.setAttribute('aria-expanded','true'); overlay.hidden=false;
      }
      if (heading.textContent !== note.title) {
        heading.textContent=note.title; body.textContent=note.body;
        link.href=note.url; link.textContent=note.source; link.hidden=!note.source;
      }
      if (output.textContent !== metric) output.textContent=metric;
      output.hidden=!metric;
    },
    aim(world: Vec3) {
      if (overlay.hidden || content.hidden) return;
      camera.worldToScreen(world, screen);
      const x=screen.x, y=screen.y;
      const startX=card.offsetLeft, startY=card.offsetTop+card.offsetHeight*.42;
      const out = screen.z < 0 || x<0 || y<0 || x>overlay.clientWidth || y>overlay.clientHeight
        || (x>=card.offsetLeft && x<=card.offsetLeft+card.offsetWidth && y>=card.offsetTop && y<=card.offsetTop+card.offsetHeight);
      line.hidden=point.hidden=out;
      if (out) return;
      point.style.left=x+'px'; point.style.top=y+'px';
      line.style.left=startX+'px'; line.style.top=startY+'px';
      line.style.width=Math.hypot(x-startX,y-startY)+'px';
      line.style.transform='rotate('+Math.atan2(y-startY,x-startX)+'rad)';
    },
    hide() { overlay.hidden=true; line.hidden=point.hidden=true; },
  };
}
