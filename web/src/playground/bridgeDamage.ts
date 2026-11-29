// Display units relative to the reconstructed span's half-width and height.
// These define a fictional deck panel and an assumed animation trigger.
export const bridgePanel = { station: .17, halfLength: .11, elevation: .345, top: .369 };
const bendLimit = .049;
const sagDuration = .32;
const fallDuration = .88;

export function bridgeDamageStart(frames: readonly number[][], hz: number) {
  const frame = frames.findIndex(([, , bend]) => Math.abs(bend) >= bendLimit);
  return frame < 0 ? Infinity : frame / hz;
}

export function bridgeDamageAt(time: number, start: number) {
  const elapsed = time - start;
  if (elapsed < 0) return { phase: 'sway', drop: 0, angle: 0 } as const;
  if (elapsed < sagDuration) {
    const progress = elapsed / sagDuration;
    return { phase: 'sag', drop: .025 * progress ** 2, angle: .035 * progress } as const;
  }
  const fall = Math.min(1, (elapsed - sagDuration) / fallDuration);
  return {
    phase: fall < 1 ? 'fall' : 'settled',
    drop: .025 + .23 * (.6 * fall + .4 * fall ** 2),
    angle: .035 + .075 * fall * (2 - fall),
  } as const;
}
