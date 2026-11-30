async (page) => {
  const shots = '/tmp/splatastrophe-trevi-quality/viewer/out/playground';
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));

  async function ready(name) {
    await page.waitForFunction(name => (
      document.querySelector('#load-status').dataset.state === 'ready' &&
      document.querySelector('#scene-name').textContent.includes(name)
    ), name);
  }

  function assert(condition, note) {
    if (!condition) throw new Error(note);
  }

  await page.goto('http://127.0.0.1:4177/?building=trevi-fountain');
  await ready('Trevi Fountain');
  const enginePath = await page.evaluate(async () => {
    const modulePath = '/@fs/tmp/splatastrophe-trevi-quality/viewer/playground/src/playground/landmark.ts';
    const source = await (await fetch(modulePath)).text();
    return source.match(/from "([^"]*\/playcanvas\.js\?[^"]+)"/)?.[1];
  });
  assert(enginePath, 'Could not identify the active PlayCanvas engine module');
  await page.evaluate(async enginePath => {
    const { Application } = await import(enginePath);
    window.treviQAGetApp = () => Application.getApplication('view');
  }, enginePath);

  async function waitForDraw() {
    await page.waitForFunction(() => {
      const app = window.treviQAGetApp();
      return typeof app?.graphicsDevice.scope.resolve('minPixelSize').value === 'number';
    });
  }

  async function state() {
    return await page.evaluate(async enginePath => {
      const { Application } = await import(enginePath);
      const app = Application.getApplication('view');
      const camera = app.root.findByName('Orbit camera');
      const building = app.root.findComponents('gsplat')[0];
      const gl = app.graphicsDevice.gl;
      const extension = gl.getExtension('WEBGL_debug_renderer_info');
      return {
        cutoff: app.scene.gsplat.minPixelSize,
        submittedCutoff: app.graphicsDevice.scope.resolve('minPixelSize').value,
        camera: [camera.getPosition().x, camera.getPosition().y, camera.getPosition().z],
        model: building.entity.name,
        unified: building.unified,
        modifier: !!building._workBufferModifier,
        quakeTime: building.getParameter('uQuakeTime'),
        renderer: extension && gl.getParameter(extension.UNMASKED_RENDERER_WEBGL),
        canvas: [gl.drawingBufferWidth, gl.drawingBufferHeight],
      };
    }, enginePath);
  }

  const canvas = page.locator('#view');
  await waitForDraw();
  const start = await state();
  assert(start.cutoff === .7 && start.submittedCutoff === .7 && start.unified, 'Trevi did not use .7 on a submitted unified draw');
  assert(start.model.includes('Trevi Fountain'), 'Trevi SOG is not the active rendered model');
  await canvas.screenshot({ path: shots + '/front.png' });
  const bounds = await canvas.boundingBox();
  await page.mouse.move(bounds.x + .65 * bounds.width, bounds.y + .6 * bounds.height);
  await page.mouse.down();
  await page.mouse.move(bounds.x + .35 * bounds.width, bounds.y + .6 * bounds.height, { steps: 9 });
  await page.mouse.up();
  const orbit = await state();
  assert(orbit.cutoff === .7 && orbit.submittedCutoff === .7 && String(orbit.camera) !== String(start.camera), 'Orbit did not move the camera with the same cutoff');
  await canvas.screenshot({ path: shots + '/orbit.png' });

  await page.getByRole('button', { name: 'Reset view' }).click();
  const cameraReset = await state();
  assert(String(cameraReset.camera) === String(start.camera), 'Reset view did not restore camera');
  const magnitude = page.getByRole('spinbutton', { name: 'Type earthquake magnitude' });
  await magnitude.fill('8');
  await magnitude.press('Tab');
  await ready('Trevi Fountain');
  await page.getByRole('button', { name: 'Play earthquake' }).click();
  await page.waitForFunction(() => {
    const building = window.treviQAGetApp()?.root.findComponents('gsplat')[0];
    return building?.getParameter('uQuakeTime') > 1;
  });
  const earthquake = await state();
  assert(earthquake.modifier && earthquake.cutoff === .7 && earthquake.submittedCutoff === .7, 'Earthquake did not use the .7 renderer');
  await page.locator('#stage').screenshot({ path: shots + '/earthquake.png' });

  await page.getByRole('button', { name: 'Reset motion' }).click();
  const motionReset = await state();
  assert(!motionReset.modifier && motionReset.cutoff === .7 && motionReset.submittedCutoff === .7, 'Reset motion did not restore intact splats at the same cutoff');
  assert(await page.locator('#landmark-motion-status').textContent() === 'Building at rest.', 'Reset message missing');
  await canvas.screenshot({ path: shots + '/reset.png' });

  async function switchBuilding(slug, name) {
    await page.locator('summary', { hasText: /^Landmarks/ }).click();
    await page.locator(`[data-scene="${slug}"]`).click();
    await ready(name);
    await waitForDraw();
    return await state();
  }

  const taj = await switchBuilding('taj-mahal', 'Taj Mahal');
  assert(taj.cutoff === 2 && taj.submittedCutoff === 2, `Unexpected Taj cutoff ${JSON.stringify(taj)}`);
  const bridge = await switchBuilding('golden-gate-bridge', 'Golden Gate Bridge');
  assert(bridge.cutoff === .7 && bridge.submittedCutoff === .7, 'Bridge cutoff changed');
  const reloaded = await switchBuilding('trevi-fountain', 'Trevi Fountain');
  assert(reloaded.cutoff === .7 && reloaded.submittedCutoff === .7 && !reloaded.modifier, 'Trevi did not restore its cutoff after switching back');
  await canvas.screenshot({ path: shots + '/switch-back.png' });
  assert(errors.length === 0, errors.join('\n'));
  return { start, orbit, cameraReset, earthquake, motionReset, taj, bridge, reloaded, errors };
}
