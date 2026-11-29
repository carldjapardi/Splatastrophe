import { ADDRESS_CLAMP_TO_EDGE, FILTER_NEAREST, PIXELFORMAT_RGBA8, Texture } from 'playcanvas';
import type { GraphicsDevice } from 'playcanvas';
import { grid, proxyScenario } from './quakeProxy';

export function createQuakeTexture(device: GraphicsDevice) {
  const texture = new Texture(device, {
    name: 'Illustrative fracture times', width: grid.x*grid.y, height: grid.z,
    format: PIXELFORMAT_RGBA8, mipmaps: false, minFilter: FILTER_NEAREST, magFilter: FILTER_NEAREST,
    addressU: ADDRESS_CLAMP_TO_EDGE, addressV: ADDRESS_CLAMP_TO_EDGE,
  });
  const pixels = texture.lock() as Uint8Array;
  proxyScenario().release.forEach((time, i) => {
    const ms = Math.min(65535, Math.round(1000*time));
    pixels[4*i] = ms & 255;
    pixels[4*i+1] = ms >> 8;
    pixels[4*i+3] = 255;
  });
  texture.unlock();
  return texture;
}
