import type { Application, CameraComponent, GSplatComponent, Vec3 } from 'playcanvas';
import type { LandmarkMotionSpec } from './catalog';
import { bridgePanel } from './bridgeDamage';
import { earthquakeDuration, earthquakeStatus } from './landmarkEarthquake';
import type { createLandmarkEarthquake } from './landmarkEarthquake';
import { createGuide } from './hazardGuide';
import { createLandmarkWater } from './landmarkWater';
import { coastalDuration } from './coastalRunup';
import { attachFlood, designFlow, floodFroude, type FloodLoads, type FloodTarget } from './floodPhysics';
import { createMeteorVisual } from './meteorVisual';
import { createOskiVisual } from './oskiVisual';
import { attachOskiPush, oskiDuration, oskiReleaseTime, planOskiPush, sampleOski, type OskiPlan } from './oskiPush';
import { attachCatSwipe, catDefaultSwipe, catDuration, catPawPose, catSwipeStart, planCatSwipe, type CatPlan, type GiantCatModel } from './catSwipe';
import { createCatVisual, loadGiantCatModel } from './catVisual';
import {
  hasMeteorPhysics, meteorDuration, meteorImpactTime, meteorStatus,
  planMeteorFlight,
} from './meteorStrike';
import { proxyScenario } from './quakeProxy';
import table from './tableRecording.json';

const nist = 'https://www.nist.gov/programs-projects/collapse-assessment-buildings-under-seismic-loading';
const noaa = 'https://www.noaa.gov/jetstream/tsunamis/tsunami-inundation';
const shakingSource = 'https://www.usgs.gov/programs/earthquake-hazards/earthquake-magnitude-energy-release-and-shaking-intensity';
const recordedShader = `
uniform vec4 uRecordedShift;
void modifySplatCenter(inout vec3 center) {
    float level = clamp((center.z - uRecordedShift.x) / uRecordedShift.y, 0.0, 1.0);
    center.x += uRecordedShift.z + level*uRecordedShift.w;
}
void modifySplatRotationScale(vec3 originalCenter, vec3 modifiedCenter, inout vec4 rotation, inout vec3 scale) {}
void modifySplatColor(vec3 center, inout vec4 color) {}
`;

export function createLandmarkHazards(app: Application, camera: CameraComponent, splats: GSplatComponent,
  centers: Float32Array | null, rotation: number, spec: LandmarkMotionSpec,
  quake: ReturnType<typeof createLandmarkEarthquake>, options: AddEventListenerOptions, bridge = false, releaseForSplat?: (id: number) => {time: number; supportLost: boolean},
  releaseForCell?: (cell: number) => {time: number; supportLost: boolean}, realMetersPerUnit?: number) {
  const { height } = quake;
  const guide = createGuide(camera,centers,rotation,spec,height,options,releaseForSplat,releaseForCell);
  const roof = guide.sample(.8,0);
  const base = guide.sample(.04,0);
  const span = bridge ? guide.sample(bridgePanel.elevation, bridgePanel.station) : roof;
  const status = document.querySelector<HTMLElement>('#landmark-motion-status')!;
  const tension = document.querySelector<HTMLButtonElement>('#landmark-tension')!;
  const legend = document.querySelector<HTMLElement>('#landmark-tension-legend')!;
  let mode: 'quake' | 'water' | 'record' | 'meteor' | 'oski' | 'cat' | null = null;
  let anchor: Vec3 = roof;
  let water: ReturnType<typeof createLandmarkWater> | undefined;
  // Tsunami on the Rapier assembly (same bodies, pose texture, and depth sort as the earthquake).
  const floodTarget = !bridge && quake.physics && 'setLoadHook' in quake.physics ? quake.physics as unknown as FloodTarget : null;
  const metersPerUnit = (quake.physics && 'metersPerUnit' in quake.physics.layout ? quake.physics.layout.metersPerUnit : undefined) ?? realMetersPerUnit;
  let flood: FloodLoads | undefined;
  const tsunamiReadout = document.querySelector<HTMLElement>('#tsunami-readout')!;
  let oski: ReturnType<typeof attachOskiPush> | undefined;
  let oskiVisual: ReturnType<typeof createOskiVisual> | undefined;
  const oskiHeight = quake.physics && 'height' in quake.physics.layout ? quake.physics.layout.height : height;
  const oskiGround = quake.physics && 'groundTop' in quake.physics.layout ? quake.physics.layout.groundTop : 0;
  const oskiPlan = floodTarget ? planOskiPush(floodTarget, oskiHeight) : null;
  let cat: ReturnType<typeof attachCatSwipe> | undefined;
  let catPlan: CatPlan | null = null;
  let catModel: Promise<GiantCatModel> | undefined;
  let catVisual: Promise<Awaited<ReturnType<typeof createCatVisual>>> | undefined;
  /** Bumped on every reset so a cat that finishes loading late does not start a stale swipe. */
  let catRun = 0;
  let disposed = false;
  let meteor = hasMeteorPhysics(quake.physics) ? quake.physics : null;
  let meteorVisual: ReturnType<typeof createMeteorVisual> | undefined;
  let meteorStruck = false;
  let elapsed = 0;
  let running = false;
  const shift = new Float32Array([spec.base[2],height,0,0]);

  function setStatus(message: string) {
    if (status.textContent !== message) status.textContent = message;
  }
  function quakeNote(time: number) {
    if (bridge) {
      anchor = span;
      const { phase } = quake.bridgeDamage(time);
      const title = phase === 'sag' ? 'A deck section begins to sag'
        : phase === 'fall' ? 'The deck section drops'
        : phase === 'settled' ? 'The deck gap remains'
        : time < earthquakeDuration ? 'The suspended span sways' : 'The span remains connected';
      const body = phase === 'sway' ? 'Deck and cables move as one.' : 'An assumed bending limit releases one roadway section.';
      guide.show({title,body,source:'USGS · magnitude and local shaking',url:shakingSource}, '');
      return;
    }
    let title: string, body: string;
    const event = guide.fracture(time);
    anchor = event?.point ?? (time < 1 ? roof : base);
    if (time >= earthquakeDuration) {
      title='Shaking complete';
      body=!Number.isFinite(quake.firstBreak?.() ?? proxyScenario().firstBreak) ? 'Every fragment stayed attached.' : releaseForSplat ? 'Some pieces chipped on landing.'
        : 'What still stands carries its own weight.';
    } else if (event?.phase === 'support') {
      title='A fragment loses support';
      body='It falls from the marked spot.';
    } else if (event?.phase === 'fracture') {
      title='A fragment reaches its strain limit';
      body='Its joint snaps and it falls free.';
    } else if (event?.phase === 'strain') {
      title='Bending stretches one face';
      body='The top lags the base; the far face compresses.';
    } else if (time < 1) {
      title='The ground starts moving';
      body='Tension builds from the base up.';
    } else {
      title='The response decays';
      body=time<(quake.firstBreak?.() ?? proxyScenario().firstBreak) ? 'All joints intact so far.' : 'Loose fragments fall and collide.';
    }
    guide.show({title,body,source:'NIST · how collapse is assessed',url:nist},'');
  }
  function reset() {
    if (mode === 'record') splats.setWorkBufferModifier(null);
    meteorVisual?.reset(); meteorStruck=false;
    oski?.dispose(); oski=undefined;
    oskiVisual?.reset();
    catRun += 1;
    cat?.dispose(); cat=undefined; catPlan=null;
    void catVisual?.then(visual => visual.reset(), () => {});
    flood?.dispose(); flood=undefined;
    water?.dispose(); water=undefined;
    tsunamiReadout.textContent='';
    mode=null; running=false; elapsed=0;
    tension.disabled=false;
    legend.hidden=tension.getAttribute('aria-pressed') !== 'true';
    guide.hide();
    quake.reset();
  }
  const motion = {
    status(time: number) {
      if (!bridge) return earthquakeStatus(time);
      const { phase } = quake.bridgeDamage(time);
      if (phase === 'settled') return 'Deck section detached. Replay or reset motion.';
      if (phase === 'fall') return 'Deck section falling…';
      if (phase === 'sag') return 'Deck section sagging…';
      return time < earthquakeDuration ? 'Suspended span swaying…' : 'Shaking complete. Span remains connected.';
    },
    start() { mode='quake'; quake.start(); quakeNote(0); },
    update(time: number) { quake.update(time); quakeNote(time); },
    reset,
  };
  function stepRecord(time: number) {
    const phase = Math.min(time*table.sampleRate, table.samples.length-1);
    const i=Math.floor(phase), mix=phase-i;
    const a=table.samples[i], b=table.samples[Math.min(i+1,table.samples.length-1)];
    const ground=a[1]+mix*(b[1]-a[1]), drift=a[2]+mix*(b[2]-a[2]);
    // Shared display gain preserves the ratio of roof drift to base displacement.
    shift[2]=ground*height*.018; shift[3]=drift*height*.018;
    splats.setParameter('uRecordedShift',shift);
    running=phase < table.samples.length-1;
    setStatus(running ? 'Playing the measured shake-table record.' : 'Recorded shaking complete.');
    guide.show({title:running ? 'Recorded roof response' : 'Shake-table replay complete',
      body:'A four-storey lab specimen, motion enlarged.',
      source:'Tondelli et al. · Test 1 · CC BY-SA 4.0',url:table.source},
      'Table '+ground.toFixed(2)+' mm · Roof drift '+drift.toFixed(2)+' mm');
    anchor=roof;
  }
  function stepWater(delta: number) {
    if (flood && floodTarget) {
      const froude = floodFroude(floodTarget.gravity,water!.scale);
      quake.update(quake.physics!.time + Math.min(1 / 15, Math.max(0,delta)*water!.timeScale/froude));
    }
    const sample = flood ? water!.draw() : water!.advance(delta);
    anchor=water!.anchor;
    sample.damaged = flood ? flood.broken > 0 : sample.damaged;
    const wet=sample.depth > .025 || (flood?.wetBodies ?? 0) > 0;
    const title=sample.damaged ? 'Floodwater dislodges exposed pieces' : sample.receding ? 'Water draws back' : wet ? 'Water reaches the landmark' : 'The wave approaches';
    const body=sample.damaged ? 'Freed pieces wash inland, then back out.'
      : sample.receding ? 'Loose debris goes with it.'
      : wet ? 'The flow loads every submerged face.'
      : 'Shallowing water slows and steepens it.';
    guide.show({title,body,source:'NOAA · tsunami physics',url:noaa},
      sample.time.toFixed(0)+' s · '+sample.depth.toFixed(1)+' m');
    tsunamiReadout.textContent = sample.depth.toFixed(1)+' m · '+Math.abs(designFlow(sample).velocity).toFixed(1)+' m/s'
      + (flood ? ' · '+flood.broken+' broken' : '');
    running=sample.time < coastalDuration;
    setStatus(running ? sample.receding ? 'The surge is receding. Wet ground and debris remain.'
      : wet ? 'Floodwater is loading the submerged parts of the building.' : 'The surge is approaching the coast.' : 'Tsunami complete. Replay or reset motion.');
  }
  function stepMeteor(delta: number) {
    elapsed+=Math.max(0,delta);
    if (meteor && !meteorStruck && elapsed>=meteorImpactTime) {
      meteor.applyMeteorStrike();
      meteorStruck=true;
    }
    quake.update(elapsed);
    const sample=meteorVisual?.update(elapsed);
    if (sample) {
      splats.setParameter('uMeteorLight', sample.light);
      splats.setParameter('uMeteorFlash', sample.flash);
    }
    const phase=meteorStatus(elapsed, meteorImpactTime, meteorDuration, quake.firstBreak?.() ?? Infinity);
    setStatus(phase);
    const incoming=elapsed<meteorImpactTime;
    const flash=elapsed>=meteorImpactTime && elapsed<meteorImpactTime+0.45;
    guide.show({
      title: incoming ? 'A meteor is incoming' : flash ? 'The meteor hits the landmark' : elapsed<meteorDuration ? 'Debris falls under gravity' : 'The impact is over',
      body: incoming ? 'Aimed at the center of mass; it will not slow.'
        : flash ? 'A radial blast opens nearby joints.'
        : 'The meteor carries on into the ground.',
      source:'', url:'',
    }, '');
    anchor=roof;
    running=elapsed<meteorDuration;
  }
  function stepOski(delta: number) {
    if (!oski || !oskiPlan || !quake.physics) return;
    quake.update(quake.physics.time + Math.min(.05, Math.max(0, delta)));
    elapsed = oski.time;
    oskiVisual?.update({...sampleOski(elapsed, oskiPlan), handX: oski.handX});
    setStatus(elapsed < 1 ? 'Oski is reaching for the building…'
      : elapsed < oskiReleaseTime ? 'Oski is pushing. The ground stays still.'
      : elapsed < oskiDuration ? 'Oski lets go. The building and debris settle…'
      : 'Push complete. Replay with another strength or reset motion.');
    running = elapsed < oskiDuration;
  }
  function stepCat(delta: number) {
    if (!cat || !catPlan || !quake.physics) return;
    quake.update(quake.physics.time + Math.min(.05, Math.max(0, delta)));
    elapsed = cat.time;
    const pose = catPawPose(catPlan, elapsed);
    void catVisual?.then(visual => { if (cat) visual.update(pose.rotation); });
    setStatus(elapsed < catSwipeStart ? 'The cat raises its right paw…'
      : !pose.done ? 'The cat swats the building. The ground stays still.'
      : elapsed < catDuration ? 'The paw comes down. Debris settles…'
      : 'Swipe complete. Replay with another speed or reset motion.');
    running = elapsed < catDuration;
  }
  const playback=app.on('update',(dt: number) => {
    if (!mode) return;
    if (running && mode==='record') { elapsed+=dt; stepRecord(elapsed); }
    if (running && mode==='water') stepWater(dt);
    if (running && mode==='oski') stepOski(dt);
    if (running && mode==='cat') stepCat(dt);
    if (mode==='meteor') {
      // Keep stepping after the official duration so leftover debris can settle.
      if (running || elapsed<meteorDuration+6) stepMeteor(dt);
    }
    guide.aim(anchor);
  });
  function bind(resetMotion: () => void, frameOski: (plan: OskiPlan, groundTop: number) => void, frameWater: (scale: number, groundTop: number) => void,
    frameCat: (plan: CatPlan, groundTop: number) => void) {
    const oskiButton = document.querySelector<HTMLButtonElement>('#landmark-oski')!;
    oskiButton.disabled = !oskiPlan;
    oskiButton.title = oskiPlan ? '' : 'This building has no supported contact surface.';
    document.querySelectorAll<HTMLInputElement>('input[name="simulation"]').forEach(tab => {
      tab.addEventListener('change', () => {
        if (tab.checked && (mode === 'oski' && tab.value !== 'oski' || mode === 'cat' && tab.value !== 'cat' || mode === 'water' && tab.value !== 'tsunami')) resetMotion();
      }, options);
    });
    oskiButton.addEventListener('click', () => {
      resetMotion();
      if (!floodTarget || !oskiPlan) return;
      quake.startStill();
      mode='oski'; running=true; elapsed=0;
      oski=attachOskiPush(floodTarget, oskiPlan, Number(document.querySelector<HTMLInputElement>('input[name="oski-strength"]:checked')!.value));
      oskiVisual ??= createOskiVisual(app, { ...oskiPlan, base: [spec.base[0], spec.base[1], spec.base[2] + oskiGround] });
      frameOski(oskiPlan, oskiGround);
      stepOski(0);
    }, options);
    const catButton = document.querySelector<HTMLButtonElement>('#landmark-cat')!;
    catButton.disabled = !floodTarget;
    catButton.title = floodTarget ? '' : 'This building has no rigid-body assembly to swat.';
    catButton.addEventListener('click', async () => {
      resetMotion();
      if (!floodTarget) return;
      const run = catRun;
      const swipe = Number(document.querySelector<HTMLInputElement>('input[name="cat-speed"]:checked')!.value) || catDefaultSwipe;
      setStatus('The giant cat is on its way…');
      try {
        catModel ??= loadGiantCatModel();
        const model = await catModel;
        catVisual ??= createCatVisual(app, model, [spec.base[0], spec.base[1], spec.base[2] + oskiGround]);
        const visual = await catVisual;
        if (run !== catRun || disposed) return;
        const plan = planCatSwipe(floodTarget, oskiHeight, model, swipe);
        if (!plan) { setStatus('This building has no surface the paw can reach.'); return; }
        quake.startStill();
        mode='cat'; running=true; elapsed=0; catPlan=plan;
        cat=attachCatSwipe(floodTarget, plan, model);
        visual.place(plan);
        frameCat(plan, oskiGround);
        stepCat(0);
      } catch (error) {
        catModel = undefined; catVisual = undefined;
        if (run === catRun && !disposed) setStatus(error instanceof Error ? error.message : 'The giant cat failed to load.');
      }
    }, options);
    document.querySelector('#landmark-recording')!.addEventListener('click',() => {
      resetMotion(); mode='record'; running=true; tension.disabled=true; legend.hidden=true;
      splats.setWorkBufferModifier({glsl:recordedShader}); stepRecord(0);
    },options);
    document.querySelector('#landmark-tsunami')!.addEventListener('click',() => {
      resetMotion(); mode='water'; running=true; tension.disabled=true; legend.hidden=true;
      if (floodTarget) quake.startStill();
      water=createLandmarkWater(app,spec,Number(document.querySelector<HTMLInputElement>('input[name="wave-size"]:checked')!.value),bridge,splats,rotation,{
        physics: !!floodTarget, groundTop: oskiGround,
        metersPerUnit,
      });
      if (floodTarget) flood=attachFlood(floodTarget,{field: water.field, scale: water.scale,
        froude: floodFroude(floodTarget.gravity, water.scale), advanceWater: water.advanceModel, surfaceImpact: true});
      frameWater(water.scale, oskiGround);
      stepWater(0);
    },options);
    document.querySelector('#landmark-meteor')!.addEventListener('click',() => {
      resetMotion();
      if (!meteor) {
        setStatus('This landmark has no rigid-body assembly to strike.');
        return;
      }
      mode='meteor'; running=true; meteorStruck=false; elapsed=0;
      tension.disabled=false;
      legend.hidden=tension.getAttribute('aria-pressed') !== 'true';
      quake.startStill();
      const flight=planMeteorFlight(meteor.centerOfMass(), height);
      meteorVisual ??= createMeteorVisual(app, { base: spec.base });
      meteorVisual.start(flight);
      stepMeteor(0);
    },options);
  }
  return { motion,bind,dispose() {
    reset(); disposed = true; oskiVisual?.dispose(); meteorVisual?.dispose(); playback.off();
    void catVisual?.then(visual => visual.dispose(), () => {});
  } };
}
