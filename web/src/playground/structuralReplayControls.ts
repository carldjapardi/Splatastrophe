import type { Application } from 'playcanvas';
import { loadStructuralReplay } from './structuralReplay';

type Replay = Awaited<ReturnType<typeof loadStructuralReplay>>;
type Viewer = { enter: () => void; leave: () => void };

export function mountStructuralReplayControls(app: Application, host: HTMLElement, source: URL, viewer: Viewer) {
  const openLabel = 'Compare with Blender 3D model';
  const controls = document.createElement('div');
  controls.dataset.replayControls = '';
  controls.className = 'simulation-options';
  controls.innerHTML = `
    <button type="button" data-replay-open aria-controls="structural-replay-panel">${openLabel}</button>
    <p class="hint" data-replay-status role="status" hidden></p>
    <fieldset id="structural-replay-panel" class="simulation-options" data-replay-panel hidden>
      <legend class="panel-heading">Blender collapse replay</legend>
      <p><strong data-replay-scenario></strong></p>
      <p class="hint">The 1978 earthquake recording is amplified to 3.2 g peak acceleration at the base of the model. The tower’s interior and material strengths are estimated.</p>
      <label class="check"><input type="checkbox" data-replay-cutaway> Interior cutaway</label>
      <button class="primary-action" type="button" data-replay-play>Play</button>
      <label for="structural-replay-time">Time <output for="structural-replay-time" aria-live="off" data-replay-readout></output></label>
      <input id="structural-replay-time" type="range" data-replay-time min="0" max="0" step="0.0625" value="0">
      <p class="hint" data-replay-event></p>
      <div class="replay-links">
        <button class="quiet-action" type="button" data-replay-reset>Reset replay</button>
        <a class="header-link" data-replay-credits>Sources and credits</a>
      </div>
    </fieldset>`;
  host.append(controls);

  const toggle = controls.querySelector<HTMLButtonElement>('[data-replay-open]')!;
  toggle.setAttribute('aria-expanded', 'false');
  const panel = controls.querySelector<HTMLFieldSetElement>('[data-replay-panel]')!;
  const status = controls.querySelector<HTMLElement>('[data-replay-status]')!;
  const scenarioTitle = controls.querySelector<HTMLElement>('[data-replay-scenario]')!;
  const cutaway = controls.querySelector<HTMLInputElement>('[data-replay-cutaway]')!;
  const play = controls.querySelector<HTMLButtonElement>('[data-replay-play]')!;
  const slider = controls.querySelector<HTMLInputElement>('[data-replay-time]')!;
  const readout = controls.querySelector<HTMLOutputElement>('[data-replay-readout]')!;
  const event = controls.querySelector<HTMLElement>('[data-replay-event]')!;
  controls.querySelector<HTMLAnchorElement>('[data-replay-credits]')!.href = new URL('ATTRIBUTION.txt', source).href;
  const lifetime = new AbortController();
  const options = { signal: lifetime.signal };

  let replay: Replay | undefined;
  let loadingReplay: Replay | undefined;
  let request: AbortController | undefined;
  let active = false;
  let playing = false;
  let elapsed = 0;
  let duration = 0;
  let currentCutaway = false;

  function seek(seconds: number) {
    elapsed = seconds;
    const roof = replay?.sample(seconds);
    const scenario = replay?.scenario;
    let marker: Replay['scenario']['markers'][number] | undefined;
    for (const item of scenario?.markers ?? []) {
      if (item.time > seconds) break;
      marker = item;
    }
    slider.value = String(seconds);
    const displayed = `${seconds.toFixed(1)} s · Roof ${roof?.toFixed(1) ?? '–'} m`;
    if (displayed !== readout.value) readout.value = displayed;
    const eventLabel = marker ? `${marker.kind} at ${marker.time.toFixed(1)} s.` : 'The tower is supported.';
    const message = roof !== undefined && roof < 22
      ? `${eventLabel} Zoom out to see the debris field.` : eventLabel;
    if (message !== event.textContent) event.textContent = message;
  }

  function setPlaying(value: boolean) {
    playing = value;
    play.textContent = value ? 'Pause' : elapsed >= duration ? 'Replay' : 'Play';
  }

  function reset() {
    seek(0);
    setPlaying(false);
  }

  function report(message = '') {
    status.textContent = message;
    status.hidden = !message;
  }

  function exit() {
    request?.abort();
    request = undefined;
    loadingReplay?.dispose();
    loadingReplay = undefined;
    panel.disabled = false;
    panel.hidden = true;
    toggle.textContent = openLabel;
    toggle.setAttribute('aria-expanded', 'false');
    report();
    setPlaying(false);
    if (!active) return;
    active = false;
    replay?.show(false);
    viewer.leave();
  }

  async function load(message: string, action: (signal: AbortSignal) => Promise<void>) {
    const pending = new AbortController();
    request?.abort();
    request = pending;
    panel.disabled = true;
    report(message);
    try {
      await action(pending.signal);
      if (!pending.signal.aborted) report();
    } catch (error) {
      if (!pending.signal.aborted) report(error instanceof Error ? error.message : 'Structural replay could not load.');
    } finally {
      if (request === pending) {
        request = undefined;
        panel.disabled = false;
        if (!active) toggle.textContent = openLabel;
      }
    }
  }

  toggle.addEventListener('click', () => {
    if (active || request) {
      exit();
      return;
    }
    toggle.textContent = 'Cancel loading';
    void load('Loading Blender model…', async signal => {
      if (!replay) {
        const player = await loadStructuralReplay(app, source, signal);
        loadingReplay = player;
        try {
          signal.throwIfAborted();
          await Promise.all([player.setView('exterior', signal), player.loadMotion(signal)]);
          signal.throwIfAborted();
          replay = player;
          scenarioTitle.textContent = player.scenario.title;
          duration = player.duration;
          slider.max = String(duration);
        } catch (error) {
          player.dispose();
          throw error;
        } finally {
          if (loadingReplay === player) loadingReplay = undefined;
        }
      }
      signal.throwIfAborted();
      viewer.enter();
      active = true;
      replay.show(true);
      panel.hidden = false;
      toggle.textContent = 'Back to simulation';
      toggle.setAttribute('aria-expanded', 'true');
      reset();
    });
  }, options);
  cutaway.addEventListener('change', () => {
    const view = cutaway.checked;
    setPlaying(false);
    void load('Loading tower surface…', async signal => {
      try {
        await replay!.setView(view ? 'cutaway' : 'exterior', signal);
        if (!signal.aborted) currentCutaway = view;
      } finally {
        if (!signal.aborted) cutaway.checked = currentCutaway;
      }
    });
  }, options);
  play.addEventListener('click', () => {
    if (!playing && elapsed >= duration) seek(0);
    setPlaying(!playing);
  }, options);
  controls.querySelector('[data-replay-reset]')!.addEventListener('click', reset, options);
  slider.addEventListener('input', () => {
    seek(slider.valueAsNumber);
    setPlaying(false);
  }, options);
  const handle = app.on('update', (dt: number) => {
    if (!playing) return;
    seek(Math.min(duration, elapsed + dt));
    if (elapsed >= duration) setPlaying(false);
  });

  return {
    exit,
    dispose() {
      exit();
      lifetime.abort();
      handle.off();
      replay?.dispose();
      controls.remove();
    },
  };
}
