/** Keep the Campanile cell layout for slender towers. */
const towerCells = { x: 12, y: 6, z: 7 };
const towerGroup = { x: 2, y: 2, z: 2 };
/** Matches `chunkPoseWidth` in quakeTexture.ts. */
const maxChunks = 80;

export interface QuakeMaterialOverrides {
  density?: number;
  strainLimit?: number;
  unsupportedDelay?: number;
  slendernessImperfection?: number;
  breakAngle?: number;
  linearDamping?: number;
  angularDamping?: number;
  friction?: number;
  restitution?: number;
  fixedTimestep?: number;
}

/** How a landmark is expected to respond in the illustrative Rapier earthquake. */
export type LandmarkQuakeKind =
  | 'tower'
  | 'statue'
  | 'hall'
  | 'gate'
  | 'pyramid'
  | 'arena'
  | 'span'
  | 'wall'
  | 'vessel'
  | 'landscape';

export interface LandmarkExtents {
  halfWidth: number;
  halfDepth: number;
  height: number;
}

export interface LandmarkQuakeGrid {
  cells: { x: number; y: number; z: number };
  group: { x: number; y: number; z: number };
}

export interface LandmarkQuakeProfile extends LandmarkExtents, LandmarkQuakeGrid {
  id: string;
  name: string;
  kind: LandmarkQuakeKind;
  /** Overrides merged on top of `quakeMaterial`. */
  material: QuakeMaterialOverrides;
}

/** Means-AABB extents from each catalog SOG, used when the splat is not loaded. */
export const landmarkQuakeExtents: Record<string, LandmarkExtents> = {
  'westmount-city-hall': { halfWidth: 1.225, halfDepth: 1.580, height: 1.311 },
  'montreal-clock-tower': { halfWidth: 0.117, halfDepth: 0.113, height: 0.702 },
  'brandenburg-gate': { halfWidth: 3.504, halfDepth: 0.524, height: 3.450 },
  'trevi-fountain': { halfWidth: 3.070, halfDepth: 2.892, height: 2.849 },
  'westminster': { halfWidth: 0.227, halfDepth: 0.400, height: 0.280 },
  'taj-mahal': { halfWidth: 0.819, halfDepth: 0.833, height: 1.047 },
  'reichstag': { halfWidth: 0.334, halfDepth: 0.405, height: 0.333 },
  'nara-temple': { halfWidth: 0.315, halfDepth: 0.277, height: 0.403 },
  'sather-tower': { halfWidth: 0.063, halfDepth: 0.063, height: 0.693 },
  'golden-gate-bridge': { halfWidth: 0.405, halfDepth: 0.010, height: 0.108 },
  'eiffel-tower': { halfWidth: 0.192, halfDepth: 0.189, height: 0.694 },
  'great-pyramid': { halfWidth: 4.755, halfDepth: 4.755, height: 4.849 },
  'chichen-itza': { halfWidth: 3.569, halfDepth: 3.569, height: 3.434 },
  'brooklyn-bridge': { halfWidth: 1.677, halfDepth: 0.212, height: 0.603 },
  'petra': { halfWidth: 0.356, halfDepth: 0.211, height: 0.704 },
  'statue-of-liberty': { halfWidth: 1.392, halfDepth: 1.416, height: 1.711 },
  'moai-tukuturi': { halfWidth: 0.608, halfDepth: 0.663, height: 1.386 },
  'colosseum': { halfWidth: 0.405, halfDepth: 0.307, height: 0.242 },
  'venus-de-milo': { halfWidth: 0.432, halfDepth: 0.444, height: 1.386 },
  'great-wall': { halfWidth: 0.916, halfDepth: 0.665, height: 0.698 },
  'parthenon': { halfWidth: 0.837, halfDepth: 0.916, height: 0.493 },
  'machu-picchu': { halfWidth: 7.254, halfDepth: 6.799, height: 11.985 },
  'cutty-sark': { halfWidth: 0.489, halfDepth: 0.169, height: 0.604 },
  'michelangelo-david': { halfWidth: 0.164, halfDepth: 0.146, height: 0.643 },
};

export const landmarkQuakeKinds: Record<string, LandmarkQuakeKind> = {
  'sather-tower': 'tower',
  'montreal-clock-tower': 'tower',
  'eiffel-tower': 'tower',
  'statue-of-liberty': 'statue',
  'venus-de-milo': 'statue',
  'moai-tukuturi': 'statue',
  'michelangelo-david': 'statue',
  'westmount-city-hall': 'hall',
  'westminster': 'hall',
  'taj-mahal': 'hall',
  'reichstag': 'hall',
  'nara-temple': 'hall',
  'parthenon': 'hall',
  'trevi-fountain': 'hall',
  'brandenburg-gate': 'gate',
  'petra': 'gate',
  'great-pyramid': 'pyramid',
  'chichen-itza': 'pyramid',
  'colosseum': 'arena',
  'golden-gate-bridge': 'span',
  'brooklyn-bridge': 'span',
  'great-wall': 'wall',
  'cutty-sark': 'vessel',
  'machu-picchu': 'landscape',
};

const kindMaterial: Record<LandmarkQuakeKind, QuakeMaterialOverrides> = {
  // Default masonry; slender shafts shed their upper storeys at M6.5.
  tower: {},
  // Figures fail at the ankles or waist and can topple.
  statue: { strainLimit: 0.007, slendernessImperfection: 0.08 },
  // Squat halls can lose roofs or corners without exploding into rubble.
  hall: { strainLimit: 0.016 },
  gate: { strainLimit: 0.012 },
  // Massive piled stone should mostly stand at M6.5.
  pyramid: { strainLimit: 0.035, slendernessImperfection: 0.02 },
  arena: { strainLimit: 0.018 },
  // Long decks can drop a mid-span section.
  span: { strainLimit: 0.01, breakAngle: 0.55 },
  wall: { strainLimit: 0.016 },
  vessel: { strainLimit: 0.012 },
  // The whole citadel mesh includes the hillside; keep it from shattering.
  landscape: { strainLimit: 0.08, slendernessImperfection: 0.02 },
};

const kindName: Record<LandmarkQuakeKind, string> = {
  tower: 'tower',
  statue: 'statue',
  hall: 'hall',
  gate: 'gate',
  pyramid: 'pyramid',
  arena: 'arena',
  span: 'span',
  wall: 'wall',
  vessel: 'vessel',
  landscape: 'landscape',
};

export function classifyLandmark(
  id: string,
  halfWidth: number,
  halfDepth: number,
  height: number,
): LandmarkQuakeKind {
  const known = landmarkQuakeKinds[id];
  if (known) return known;
  const span = 2 * Math.max(halfWidth, halfDepth);
  const thin = 2 * Math.min(halfWidth, halfDepth);
  const slender = height / Math.max(span, 1e-6);
  if (slender >= 2) return 'tower';
  if (slender >= 1.3) return 'statue';
  if (span / Math.max(height, 1e-6) >= 4 && thin / span < 0.25) return 'span';
  return 'hall';
}

/**
 * Build a cell grid that follows the landmark's proportions and stays
 * within the 80-slot pose texture. Towers keep the Campanile 12×6×7 / 2×2×2
 * layout that already looks right in the playground.
 */
export function gridForExtents(
  halfWidth: number,
  halfDepth: number,
  height: number,
  kind: LandmarkQuakeKind,
): LandmarkQuakeGrid {
  if (kind === 'tower') {
    const slender = height / (2 * Math.max(halfWidth, halfDepth));
    // The Campanile 72-chunk shaft is stable only when the tower is
    // needle-thin. Wider shafts (clock, Eiffel) use chunkier cells so
    // self-weight does not auto-break the stack.
    if (slender >= 4) return { cells: { ...towerCells }, group: { ...towerGroup } };
    return { cells: { x: 6, y: 6, z: 8 }, group: { x: 2, y: 2, z: 2 } };
  }
  const sizes = [2 * halfWidth, 2 * halfDepth, height];
  const longest = Math.max(...sizes, 1e-6);
  const alongLong = kind === 'span' || kind === 'wall' ? 12 : kind === 'pyramid' || kind === 'landscape' ? 6 : 8;
  const counts = sizes.map((size) => {
    const ratio = size / longest;
    if (ratio < 0.06) return 1;
    if (ratio < 0.16) return 2;
    return Math.max(2, Math.round(ratio * alongLong));
  });
  let [cx, cy, cz] = counts;
  const budget = maxChunks;
  const product = () => cx * cy * cz;
  const shrink = () => {
    const max = Math.max(cx, cy, cz);
    if (cx === max && cx > 1) cx -= 1;
    else if (cy === max && cy > 1) cy -= 1;
    else if (cz > 1) cz -= 1;
    else if (cx > 1) cx -= 1;
    else if (cy > 1) cy -= 1;
  };
  let guard = 0;
  while (product() > budget && guard++ < 40) shrink();
  return { cells: { x: cx, y: cy, z: cz }, group: { x: 1, y: 1, z: 1 } };
}

export function profileForLandmark(
  id: string,
  name: string,
  extents: LandmarkExtents,
): LandmarkQuakeProfile {
  const kind = classifyLandmark(id, extents.halfWidth, extents.halfDepth, extents.height);
  const grid = gridForExtents(extents.halfWidth, extents.halfDepth, extents.height, kind);
  return {
    id,
    name,
    kind,
    halfWidth: extents.halfWidth,
    halfDepth: extents.halfDepth,
    height: extents.height,
    ...grid,
    material: { ...kindMaterial[kind] },
  };
}

export function catalogQuakeProfiles(): LandmarkQuakeProfile[] {
  return Object.entries(landmarkQuakeExtents).map(([id, extents]) =>
    profileForLandmark(id, id, extents));
}

export { kindName };
