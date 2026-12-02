import { loadCatalog, loadFixture } from '../../../playground/catalog';
import { createSceneLoader } from '../../../playground/loading';
import { mountLandmark } from '../../../playground/landmark';
import { mountViewer } from '../../../playground/viewer';

import { scenarioPga, setMagnitude } from '../../../playground/quakeProxy';
import { maxGroundMotionMagnitude } from '../../../playground/underSiteQuake';
const picker = required<HTMLDetailsElement>('scene-picker');
const gallery = required<HTMLElement>('scene-gallery');
const featuredScenes = required<HTMLElement>('scene-featured');
const moreScenes = required<HTMLElement>('scene-additional');
const moreToggle = required<HTMLButtonElement>('scene-more');
const featuredIds = ['westmount-city-hall', 'montreal-clock-tower', 'sather-tower'];
const sceneName = required<HTMLElement>('scene-name');
const reload = required<HTMLButtonElement>('reload');
const retry = required<HTMLButtonElement>('retry');
const controls = required<HTMLFieldSetElement>('controls');
const landmarkControls = required<HTMLElement>('landmark-controls');
const landmarkMotion = required<HTMLFieldSetElement>('landmark-motion');
const status = required<HTMLElement>('load-status');
const errorBox = required<HTMLElement>('load-error');
const errorText = required<HTMLElement>('error-message');
const description = required<HTMLElement>('building-description');
const attribution = required<HTMLElement>('attribution');
const events = new AbortController();
const options = { signal: events.signal };
moreToggle.addEventListener('click', () => {
  const expanded = moreScenes.hidden;
  moreScenes.hidden = !expanded;
  moreToggle.setAttribute('aria-expanded', String(expanded));
  moreToggle.textContent = expanded ? 'See less' : 'See more';
}, options);
const sidebarTabs = Array.from(document.querySelectorAll<HTMLButtonElement>('.sidebar-tabs [role="tab"]'));
function showSidebar(index: number) {
  sidebarTabs.forEach((tab, i) => {
    const selected = i === index;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    required<HTMLElement>(tab.getAttribute('aria-controls')!).hidden = !selected;
  });
}
sidebarTabs.forEach((tab, index) => {
  tab.addEventListener('click', () => showSidebar(index), options);
  tab.addEventListener('keydown', event => {
    const destinations: Record<string, number | undefined> = { ArrowLeft: 1 - index, ArrowRight: 1 - index, Home: 0, End: 1 };
    const next = destinations[event.key];
    if (next === undefined) return;
    event.preventDefault();
    showSidebar(next);
    sidebarTabs[next].focus();
  }, options);
});
const loader = createSceneLoader<{ landmark: boolean; dispose(): void }>();
let selectedId = new URLSearchParams(location.search).get('building');
let sequence = 0;

async function load() {
  const request = ++sequence;
  controls.disabled = true;
  landmarkMotion.disabled = true;
  landmarkControls.hidden = true;
  status.textContent = 'Loading building…';
  status.dataset.state = 'loading';
  errorBox.hidden = true;
  document.body.dataset.ready = '0';
  document.querySelector('#stage')!.setAttribute('aria-busy', 'true');
  try {
    const requestedId = selectedId;
    const viewer = await loader.replace(async (signal) => {
      const entries = await loadCatalog(signal);
      signal.throwIfAborted();
      const entry = entries.find((entry) => entry.id === requestedId) ?? entries[0];
      selectedId = entry.id;
      sceneName.textContent = entry.name;
      const cards = new Map(entries.map(scene => {
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.scene = scene.id;
        button.setAttribute('aria-pressed', String(scene.id === entry.id));
        const image = document.createElement('img');
        image.src = '/models/previews/'+encodeURIComponent(scene.id)+'.webp';
        image.alt = '';
        image.width = 288;
        image.height = 160;
        image.loading = 'lazy';
        const name = document.createElement('span');
        name.textContent = scene.name;
        button.append(image,name);
        return [scene.id, button] as const;
      }));
      const featuredCards = featuredIds.flatMap(id => {
        const card = cards.get(id);
        if (!card) return [];
        cards.delete(id);
        return [card];
      });
      featuredScenes.replaceChildren(...featuredCards);
      moreScenes.replaceChildren(...cards.values());
      moreToggle.hidden = cards.size === 0;
      description.textContent = entry.description;
      attribution.textContent = entry.attribution;
      if (entry.fixture === 'static-sog') return { landmark: true, ...await mountLandmark(entry, signal) };
      const fixture = await loadFixture(entry, signal);
      const viewer = await mountViewer(entry, fixture, signal);
      return { landmark: false, dispose: () => viewer.dispose() };
    });
    if (!viewer || request !== sequence) return;
    controls.disabled = viewer.landmark;
    controls.hidden = viewer.landmark;
    landmarkControls.hidden = !viewer.landmark;
    landmarkMotion.hidden = !viewer.landmark;
    landmarkMotion.disabled = !viewer.landmark;
    document.body.dataset.building = viewer.landmark ? 'landmark' : 'tower';
    status.textContent = viewer.landmark ? 'Ready · Gaussian reconstruction' : 'Ready · procedural fixture';
    status.dataset.state = 'ready';
  } catch (error) {
    if (request !== sequence) return;
    status.textContent = 'Unable to load';
    status.dataset.state = 'error';
    errorText.textContent = error instanceof Error ? error.message : String(error);
    errorBox.hidden = false;
  } finally {
    if (request === sequence) document.querySelector('#stage')!.setAttribute('aria-busy', 'false');
  }
}
const magnitude = required<HTMLInputElement>('quake-magnitude');
const typedMagnitude = required<HTMLInputElement>('quake-number');
const simulations = Array.from(landmarkMotion.querySelectorAll<HTMLInputElement>('input[name="simulation"]'));
for (const tab of simulations) {
  tab.addEventListener('change', () => {
    for (const option of simulations) required<HTMLElement>(`${option.value}-simulation`).hidden = !option.checked;
  }, options);
}
function describeSite() {
  const m = Number(magnitude.value);
  const estimate = `${scenarioPga().toFixed(3)} g`;
  const shaking = m > maxGroundMotionMagnitude
    ? `${m === 10 ? 'Hypothetical Mw 10' : m === 9 ? 'Mw 9 · Tsukidate peak reference' : 'Illustrative stress test'} · ${estimate} target PGA · synthetic horizontal shaking`
    : `BSSA14 median estimate ${estimate} peak acceleration`;
  required<HTMLElement>('quake-site').textContent = `Fault beneath site · reference rock · ${shaking}`;
}
setMagnitude(Number(magnitude.value), 'under-site');
describeSite();
magnitude.addEventListener('input', () => { typedMagnitude.value = magnitude.value; },options);
for (const field of [magnitude,typedMagnitude]) {
  field.addEventListener('change', () => {
    const input = Number.isFinite(field.valueAsNumber) ? field.valueAsNumber : Number(magnitude.value);
    magnitude.value = String(input);
    typedMagnitude.value = magnitude.value;
    setMagnitude(Number(magnitude.value), 'under-site');
    describeSite();
    void load();
  },options);
}
reload.addEventListener('click', () => void load(), options);
retry.addEventListener('click', () => void load(), options);
gallery.addEventListener('click', event => {
  const target = event.target;
  const card = target instanceof Element ? target.closest<HTMLButtonElement>('button[data-scene]') : null;
  if (!card?.dataset.scene) return;
  picker.open = false;
  picker.querySelector('summary')?.focus();
  if (card.dataset.scene === selectedId && status.dataset.state === 'ready') return;
  selectedId = card.dataset.scene;
  const url = new URL(location.href);
  url.searchParams.set('building',selectedId);
  history.replaceState(null,'',url);
  void load();
},options);
function dispose() {
  sequence += 1;
  events.abort();
  loader.dispose();
}
window.addEventListener('pagehide', (event) => { if (!event.persisted) dispose(); }, options);
if (import.meta.hot) import.meta.hot.dispose(dispose);
void load();

function required<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Playground markup is missing ${id}`);
  return element as T;
}
