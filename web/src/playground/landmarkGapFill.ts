import {
  Color, PIXELFORMAT_RGBA8, RenderPassShaderQuad, RenderTarget, SEMANTIC_POSITION, ShaderUtils, Texture,
} from 'playcanvas';
import type { Application, CameraComponent } from 'playcanvas';
import fragmentShader from './landmarkGapFill.glsl?raw';

export function createLandmarkGapFill(app: Application, camera: CameraComponent, canvas: HTMLCanvasElement) {
  const device = app.graphicsDevice;
  const clearColor = camera.clearColor.clone();
  const transparent = new Color(0, 0, 0, 0);
  const background = new Float32Array([clearColor.r, clearColor.g, clearColor.b]);
  const offset = new Float32Array(2);
  let stop: (() => void) | undefined;

  function setEnabled(enabled: boolean) {
    if (!enabled) {
      stop?.();
      stop = undefined;
      return;
    }
    if (stop) return;

    const width = Math.max(1, device.width);
    const height = Math.max(1, device.height);
    const color = Texture.createDataTexture2D(device, 'Landmark coverage', width, height, PIXELFORMAT_RGBA8);
    const target = new RenderTarget({ colorBuffer: color, samples: 1 });
    const composite = new RenderPassShaderQuad(device);
    composite.name = 'Landmark gap fill';
    composite.shader = ShaderUtils.createShader(device, {
      uniqueName: composite.name,
      vertexGLSL: `
        attribute vec2 aPosition;
        varying vec2 vUv0;
        void main(void) {
          gl_Position = vec4(aPosition, 0.0, 1.0);
          vUv0 = (aPosition + 1.0) * 0.5;
        }
      `,
      fragmentGLSL: fragmentShader,
      attributes: { aPosition: SEMANTIC_POSITION },
    });
    composite.init(null);
    const source = device.scope.resolve('uLandmarkColor');
    const backgroundUniform = device.scope.resolve('uLandmarkBackground');
    const sampleOffset = device.scope.resolve('uFillOffset');

    camera.renderTarget = target;
    camera.clearColor = transparent;
    const beforeRender = app.on('prerender', () => {
      const width = Math.max(1, device.width);
      const height = Math.max(1, device.height);
      if (target.width !== width || target.height !== height) target.resize(width, height);
    });
    const afterRender = app.on('postrender', () => {
      // Search four CSS pixels in each direction at any supported pixel ratio.
      offset[0] = 4 / Math.max(canvas.clientWidth, 1);
      offset[1] = 4 / Math.max(canvas.clientHeight, 1);
      source.setValue(color);
      backgroundUniform.setValue(background);
      sampleOffset.setValue(offset);
      composite.render();
    });
    stop = () => {
      beforeRender.off();
      afterRender.off();
      camera.renderTarget = null;
      camera.clearColor = clearColor;
      composite.destroy();
      target.destroy();
      color.destroy();
    };
  }

  return { setEnabled, dispose: () => setEnabled(false) };
}
