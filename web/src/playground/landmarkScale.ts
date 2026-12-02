/**
 * Published heights (metres, ground to the highest point of the captured structure) used to put
 * the tsunami's water depth in true metres. Landmarks with structural models carry their own
 * metre scale. Entries marked "estimate" have no published figure for what the scan covers.
 */
export const landmarkRealHeight: Record<string, number> = {
  'westmount-city-hall': 22, // estimate: three storeys with a central tower
  'golden-gate-bridge': 227, // towers above the water
  'brooklyn-bridge': 84.3, // towers above the water
  'great-wall': 100, // estimate: wall plus the hillside relief the drone survey covers
  'machu-picchu': 290, // citadel (2,430 m) to the Huayna Picchu summit (2,720 m)
  'sand-castle': 10, // catalog: about 10 m tall
  'montreal-clock-tower': 45,
  'trevi-fountain': 26.3,
  'westminster': 96, // Elizabeth Tower
  'taj-mahal': 73,
  'reichstag': 47, // with the dome
  'nara-temple': 49, // Tōdai-ji Daibutsuden
  'eiffel-tower': 330,
  'great-pyramid': 139,
  'chichen-itza': 30, // El Castillo with its temple
  'petra': 39, // Al-Khazneh
  'statue-of-liberty': 93, // ground to torch
  'moai-tukuturi': 3.7,
  'colosseum': 48,
  'venus-de-milo': 2.04,
  'parthenon': 13.7,
  'cutty-sark': 46.9, // main mast
  'michelangelo-david': 5.17,
};

/** Metres per scene unit from the landmark's real height and its splat height, if known. */
export function landmarkMetersPerUnit(id: string, sceneHeight: number): number | undefined {
  const real = landmarkRealHeight[id];
  return real && Number.isFinite(sceneHeight) && sceneHeight > 0 ? real / sceneHeight : undefined;
}
