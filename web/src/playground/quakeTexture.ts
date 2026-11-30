import { ADDRESS_CLAMP_TO_EDGE, FILTER_NEAREST, PIXELFORMAT_RGBA8, PIXELFORMAT_RGBA32F, Texture } from 'playcanvas';
import type { GraphicsDevice } from 'playcanvas';
import { grid, proxyScenario } from './quakeProxy';
import type { LandmarkQuakeSim } from './landmarkQuakeSim';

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

export const chunkPoseWidth = 80;

export function createCellChunkTexture(
  device: GraphicsDevice,
  cellToChunk: Uint16Array,
  cells: { x: number; y: number; z: number } = { x: grid.x, y: grid.y, z: grid.z },
) {
  const texture = new Texture(device, {
    name: 'Earthquake cell chunks', width: cells.x * cells.y, height: cells.z,
    format: PIXELFORMAT_RGBA8, mipmaps: false, minFilter: FILTER_NEAREST, magFilter: FILTER_NEAREST,
    addressU: ADDRESS_CLAMP_TO_EDGE, addressV: ADDRESS_CLAMP_TO_EDGE,
  });
  const pixels = texture.lock() as Uint8Array;
  for (let i = 0; i < cellToChunk.length; i++) {
    pixels[4 * i] = cellToChunk[i] & 255;
    pixels[4 * i + 3] = 255;
  }
  texture.unlock();
  return texture;
}

export function createChunkPoseTexture(device: GraphicsDevice) {
  return new Texture(device, {
    name: 'Earthquake chunk poses', width: chunkPoseWidth, height: 3,
    format: PIXELFORMAT_RGBA32F, mipmaps: false, minFilter: FILTER_NEAREST, magFilter: FILTER_NEAREST,
    addressU: ADDRESS_CLAMP_TO_EDGE, addressV: ADDRESS_CLAMP_TO_EDGE,
  });
}

/** Row 0: rest pivot + stress; row 1: world position; row 2: quaternion. */
export function writeChunkPoses(texture: Texture, sim: LandmarkQuakeSim) {
  const pixels = texture.lock() as Float32Array;
  const width = texture.width;
  const fill = (row: number, col: number, x: number, y: number, z: number, w: number) => {
    const i = 4 * (row * width + col);
    pixels[i] = x; pixels[i + 1] = y; pixels[i + 2] = z; pixels[i + 3] = w;
  };
  const poses = new Map(sim.poses().map((pose) => [pose.id, pose]));
  for (const chunk of sim.layout.chunks) {
    const pose = poses.get(chunk.id);
    fill(0, chunk.index, chunk.pivot[0], chunk.pivot[1], chunk.pivot[2], sim.stress[chunk.index] ?? 0);
    if (pose) {
      fill(1, chunk.index, pose.position[0], pose.position[1], pose.position[2], 1);
      fill(2, chunk.index, pose.rotation[0], pose.rotation[1], pose.rotation[2], pose.rotation[3]);
    } else {
      fill(1, chunk.index, chunk.pivot[0], chunk.pivot[1], chunk.pivot[2], 1);
      fill(2, chunk.index, 0, 0, 0, 1);
    }
  }
  texture.unlock();
}
