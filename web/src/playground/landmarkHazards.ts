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
  const structuralMetersPerUnit = quake.physics && 'metersPerUnit' in quake.physics.layout ? quake.physics.layout.metersPerUnit : undefined;
  const metersPerUnit = structuralMetersPerUnit ?? realMetersPerUnit;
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
      const body = phase === 'sway' ? 'The deck and suspension system sway together. The heat map shows relative bending across the span.'
        : 'In this hypothetical sequence, an assumed bending limit releases one roadway section. The marker indicates its starting location. Actual shaking depends on distance and local ground conditions.';
      guide.show({title,body,source:'USGS · magnitude and local shaking',url:shakingSource}, 'Illustrative bridge response');
      return;
    }
    let title: string, body: string;
    const event = guide.fracture(time);
    anchor = event?.point ?? (time < 1 ? roof : base);
    if (time >= earthquakeDuration) {
      title='Shaking complete';
      body=!Number.isFinite(quake.firstBreak?.() ?? proxyScenario().firstBreak) ? 'The sway subsided and all fragments remained attached at this magnitude.' : releaseForSplat ? 'Larger pieces have settled. Some split into smaller chips when they hit the ground in this animation.'
        : 'Detached pieces fall under gravity and settle on the ground. Joints that remain standing still carry their own weight.';
    } else if (event?.phase === 'support') {
      title='A fragment loses support';
      body='The model released the support below this fragment. The marker shows where the fragment started before it fell.';
    } else if (event?.phase === 'fracture') {
      title='A fragment reaches its strain limit';
      body='Bending reached the assumed strain limit at this fragment’s support. The marker shows where the fragment started.';
    } else if (event?.phase === 'strain') {
      title='Bending stretches one face';
      body='As the base moves, the upper structure lags. Bending stretches one face and compresses the other. The marker follows a stretched surface sample.';
    } else if (time < 1) {
      title='The ground starts moving';
      body='A horizontal pulse drives a damped bending model. The assumed stiffness and mass determine how the upper structure follows the base.';
    } else {
      title='The response decays';
      body=time<(quake.firstBreak?.() ?? proxyScenario().firstBreak) ? 'Damping reduces the sway. The model has kept its connections intact so far.' : 'Detached fragments fall under gravity and collide with the ground and with each other.';
    }
    guide.show({title,body,source:'NIST · how collapse is assessed',url:nist},'Illustrative structural model');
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
      body:'Table and roof motion come from a four-storey laboratory specimen. Motion is enlarged on this landmark. Intermediate heights are interpolated.',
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
    const body=sample.damaged ? (flood ? 'Drag and buoyancy from the flow exceeded the assumed bond strength of some submerged pieces. Members still pinned by the weight above stay in place; freed pieces are carried inland, tumble, and settle under gravity.'
      : 'Sustained flow exceeded the assumed resistance of some submerged fragment groups. The current carries released pieces inland and they settle as the water withdraws.') : sample.receding ? 'Water drains back down the idealized beach as the wave passes. The marker follows the wet edge.'
      : wet ? 'The dry shelf is now wet. The depth is computed along one shoreline transect. Flow around individual walls is outside this model.'
      : 'A long pulse travels from deeper water onto a sloping beach. Shallower water slows the wave. The marker tracks its advancing shoreline.';
    guide.show({title,body,source:'NOAA · tsunami physics',url:noaa},
      'Idealized coast · '+sample.time.toFixed(0)+' s · '+sample.depth.toFixed(2)+' m at landmark · physics-synced');
    tsunamiReadout.textContent = sample.depth.toFixed(2)+' m at the base · '+Math.abs(designFlow(sample).velocity).toFixed(1)+' m/s design flow'
      + (flood ? ' · '+flood.wetBodies+' wet members · '+flood.broken+' broken joints' : '');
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
      body: incoming ? 'An orange fireball is aimed at the building’s center of mass. It will not slow or bounce when it hits. Joints have not yet been released.'
        : flash ? 'The meteor plows through the mass center at constant speed. A radial blast opens nearby joints; pieces in the path are shoved aside.'
        : 'The meteor continues into the ground and fades once it is well past the building. Broken pieces lose energy when they hit the ground and settle under gravity. The strike is illustrative, not a cratering model.',
      source:'Illustrative impact model', url:shakingSource,
    }, incoming ? 'Approaching the mass center' : flash ? 'Impulse and blast at the mass center' : 'Gravity and contact');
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
    document.querySelector<HTMLElement>('#tsunami-scale-note')!.textContent = structuralMetersPerUnit
      ? 'Water uses the structural model’s metre scale.'
      : metersPerUnit ? `Water is scaled to the landmark’s real height (${Math.round(height * metersPerUnit)} m).`
      : bridge ? 'Water uses an approximate bridge scale.' : 'Approximate scale: the widest building footprint is assumed to be 45 m.';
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
      oski=attachOskiPush(floodTarget, oskiPlan, Number(document.querySelector<HTMLSelectElement>('#oski-strength')!.value));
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
      const swipe = Number(document.querySelector<HTMLSelectElement>('#cat-speed')!.value) || catDefaultSwipe;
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
      water=createLandmarkWater(app,spec,Number(document.querySelector<HTMLSelectElement>('#wave-size')!.value),bridge,splats,rotation,{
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
