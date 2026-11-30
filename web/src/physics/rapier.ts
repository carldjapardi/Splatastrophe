import RAPIER from '@dimforge/rapier3d-compat';

let rapierReady: Promise<void> | null = null;

/** Initialize the inlined Rapier WASM module once per page (or test process). */
export function ensureRapier(): Promise<void> {
  if (!rapierReady) rapierReady = RAPIER.init();
  return rapierReady;
}

export { RAPIER };
