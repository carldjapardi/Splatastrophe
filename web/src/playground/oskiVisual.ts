import { calculateNormals, Color, Entity, Mesh, MeshInstance, Quat, StandardMaterial, Vec3 } from 'playcanvas';
import type { Application } from 'playcanvas';

export function createOskiVisual(app: Application, options: {
  base: readonly [number, number, number];
  height: number;
  faceX: number;
  handY: number;
  handZ: number;
  radius: number;
}) {
  const height = Math.max(options.height, .001) * 1.15;
  const hipX = (options.faceX - .4 * options.height) / height;
  const root = new Entity('Oski');
  root.setLocalPosition(...options.base);
  root.setLocalScale(height, height, height);
  app.root.addChild(root);
  const materials: StandardMaterial[] = [];

  function material(name: string, color: [number, number, number], gloss = 4) {
    const result = new StandardMaterial();
    result.name = name;
    result.diffuse.set(...color);
    result.emissive.set(color[0] * .16, color[1] * .16, color[2] * .16);
    result.specular.set(.025, .025, .025);
    result.shininess = gloss;
    result.update();
    materials.push(result);
    return result;
  }

  const fur = material('Dark chestnut costume fur', [.265, .137, .065]);
  const muzzle = material('Sand colored face mask', [.76, .60, .39]);
  const earInner = material('Soft brown inner ears', [.17, .075, .032]);
  const dark = material('Black embroidered eyes and smile', [.019, .014, .011]);
  const nose = material('Black rounded costume nose', [.012, .011, .01], 18);
  nose.specular.set(.085, .085, .085);
  nose.update();
  const navy = material('Berkeley navy wool', [.055, .085, .17]);
  const ribbing = material('Navy cardigan ribbing', [.065, .10, .19]);
  const gold = material('California gold applique', [.97, .70, .14]);
  const khaki = material('Warm khaki trousers', [.65, .55, .39]);
  const seam = material('Khaki seams', [.51, .42, .28]);
  const white = material('Ivory cotton gloves', [.98, .95, .84]);
  const eyeCream = material('Cream embroidered eye arches', [.79, .74, .60]);
  const shoe = material('Golden suede shoes', [.74, .49, .16]);
  const sole = material('Honey rubber soles', [.40, .23, .075]);

  function part(name: string, parent: Entity, mat: StandardMaterial,
    position: readonly [number, number, number], scale: readonly [number, number, number],
    type: 'sphere' | 'box' | 'cylinder' = 'sphere') {
    const entity = new Entity(name);
    entity.addComponent('render', { type, material: mat, castShadows: false, receiveShadows: false });
    entity.setLocalPosition(...position);
    entity.setLocalScale(...scale);
    parent.addChild(entity);
    return entity;
  }

  const direction = new Vec3();
  const rotation = new Quat();
  function segment(entity: Entity, from: Vec3, to: Vec3, width: number, depth = width) {
    direction.sub2(to, from);
    const length = direction.length();
    entity.setLocalPosition((from.x + to.x) * .5, (from.y + to.y) * .5, (from.z + to.z) * .5);
    rotation.setFromDirections(Vec3.UP, direction.normalize());
    entity.setLocalRotation(rotation);
    entity.setLocalScale(width, Math.max(length, .001), depth);
  }

  function trim(name: string, parent: Entity, mat: StandardMaterial,
    from: readonly [number, number, number], to: readonly [number, number, number], width: number) {
    const entity = part(name, parent, mat, [0, 0, 0], [1, 1, 1], 'cylinder');
    segment(entity, new Vec3(...from), new Vec3(...to), width);
    return entity;
  }

  function surface(name: string, parent: Entity, mat: StandardMaterial, positions: number[], indices: number[]) {
    const mesh = new Mesh(app.graphicsDevice);
    mesh.setPositions(positions);
    mesh.setNormals(calculateNormals(positions, indices));
    mesh.setIndices(indices);
    mesh.update();
    const entity = new Entity(name);
    entity.addComponent('render', {
      meshInstances: [new MeshInstance(mesh, mat)], castShadows: false, receiveShadows: false,
    });
    parent.addChild(entity);
    return entity;
  }

  type Ring = readonly [z: number, radiusX: number, radiusY: number, centerX: number];
  function tailored(name: string, parent: Entity, mat: StandardMaterial, rings: readonly Ring[], alongY = false) {
    const positions: number[] = [];
    const indices: number[] = [];
    const sides = 48;
    for (const [z, rx, ry, cx] of rings) {
      for (let i = 0; i < sides; i++) {
        const theta = i / sides * Math.PI * 2;
        const x = cx + rx * Math.cos(theta);
        const y = ry * Math.sin(theta);
        positions.push(x, alongY ? z : y, alongY ? -y : z);
      }
    }
    for (let j = 0; j < rings.length - 1; j++) {
      for (let i = 0; i < sides; i++) {
        const a = j * sides + i;
        const b = j * sides + (i + 1) % sides;
        indices.push(a, b, a + sides, b, b + sides, a + sides);
      }
    }
    for (const end of [0, rings.length - 1]) {
      const [z, , , cx] = rings[end];
      const center = positions.length / 3;
      positions.push(cx, alongY ? z : 0, alongY ? 0 : z);
      for (let i = 0; i < sides; i++) {
        const a = end * sides + i;
        const b = end * sides + (i + 1) % sides;
        indices.push(center, end === 0 ? b : a, end === 0 ? a : b);
      }
    }
    return surface(name, parent, mat, positions, indices);
  }

  function frontAt(rings: readonly Ring[], y: number, z: number) {
    let upper = 1;
    while (upper < rings.length - 1 && rings[upper][0] < z) upper++;
    const a = rings[upper - 1];
    const b = rings[upper];
    const t = Math.max(0, Math.min(1, (z - a[0]) / (b[0] - a[0])));
    const rx = a[1] + (b[1] - a[1]) * t;
    const ry = a[2] + (b[2] - a[2]) * t;
    return a[3] + (b[3] - a[3]) * t + rx * Math.sqrt(Math.max(0, 1 - (y / ry) ** 2));
  }

  function stitched(name: string, parent: Entity, mat: StandardMaterial, rings: readonly Ring[],
    points: readonly (readonly [number, number])[], width: number) {
    const positions: number[] = [];
    const indices: number[] = [];
    for (let i = 0; i < points.length; i++) {
      const before = points[Math.max(0, i - 1)];
      const after = points[Math.min(points.length - 1, i + 1)];
      const dy = after[0] - before[0];
      const dz = after[1] - before[1];
      const length = Math.hypot(dy, dz);
      for (const side of [-1, 1]) {
        const y = points[i][0] - side * dz / length * width * .5;
        const z = points[i][1] + side * dy / length * width * .5;
        positions.push(frontAt(rings, y, z) + .0018, y, z);
      }
      if (i > 0) {
        const a = (i - 1) * 2;
        indices.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
      }
    }
    return surface(name, parent, mat, positions, indices);
  }

  function sleeve(name: string, mat: StandardMaterial, taper: number) {
    return tailored(name, root, mat, [
      [-.56, .34, .34, 0], [-.46, .46, .46, 0], [-.2, .51, .51, 0],
      [.15, .49, .49, 0], [.45, taper, taper, 0], [.56, taper * .8, taper * .8, 0],
    ], true);
  }

  const body = new Entity('Oski planted hip pivot');
  root.addChild(body);
  body.setLocalPosition(hipX, 0, .36);
  const torso: Ring[] = [
    [-.035, .105, .15, .005], [-.015, .12, .159, .005], [.05, .126, .163, .008],
    [.14, .13, .165, .012], [.23, .116, .162, .002], [.275, .099, .151, -.005],
    [.307, .077, .117, -.008], [.325, .058, .078, -.008],
  ];
  tailored('Loose tailored navy cardigan', body, navy, torso);
  tailored('Soft ribbed cardigan hem', body, ribbing, [
    [-.038, .108, .152, .005], [-.025, .117, .158, .005], [-.012, .121, .16, .005],
  ]);
  part('Cream undershirt at collar', body, white, [.015, 0, .316], [.118, .132, .035]);
  for (const side of [-1, 1]) {
    stitched('Rounded cardigan neckline', body, ribbing, torso,
      [[side * .066, .313], [side * .047, .294], [side * .02, .281], [0, .278]], .013);
    stitched('Soft cardigan pocket welt', body, ribbing, torso,
      [[side * .058, .065], [side * .087, .062], [side * .121, .066]], .009);
  }
  stitched('Navy button placket', body, ribbing, torso,
    [[0, -.029], [0, .05], [0, .14], [0, .23], [0, .28]], .014);
  for (let i = 0; i < 5; i++) {
    const z = .25 - i * .06;
    part('Small cardigan button', body, seam, [frontAt(torso, -.002, z) + .003, -.002, z], [.006, .008, .008]);
  }
  stitched('Large varsity gold C', body, gold, torso, [
    [.027, .027], [.018, .037], [-.017, .037], [-.03, .025],
    [-.03, -.025], [-.017, -.037], [.018, -.037], [.027, -.027],
  ].map(([y, z]) => [y - .079, z + .239] as const), .017);

  part('Brown fur at collar', body, fur, [-.012, 0, .337], [.135, .16, .075]);
  const head = new Entity('Oski expressive head');
  body.addChild(head);
  head.setLocalPosition(-.005, 0, .47);
  tailored('Long brown fur hood', head, fur, [
    [-.16, .025, .025, .023], [-.145, .066, .073, .008], [-.11, .095, .107, -.006],
    [-.055, .107, .122, -.013], [.035, .106, .126, -.014], [.1, .089, .115, -.02],
    [.145, .063, .09, -.025], [.165, .025, .043, -.025], [.168, .004, .008, -.025],
  ]);
  const face: Ring[] = [
    [-.147, .006, .018, .061], [-.133, .026, .056, .069], [-.108, .043, .079, .078],
    [-.065, .052, .096, .079], [-.015, .052, .103, .081], [.045, .046, .1, .081],
    [.097, .03, .087, .075], [.123, .014, .061, .066], [.132, .004, .022, .056],
  ];
  tailored('Single oval tan face mask', head, muzzle, face);
  for (const side of [-1, 1]) {
    part('Compact ear tucked in fur', head, fur, [-.027, side * .095, .135], [.067, .067, .065]);
    part('Inset ear velvet', head, earInner, [.002, side * .097, .137], [.009, .034, .033]);
    for (const [name, mat, radius, tall, offset, shift] of [
      ['Inset eye outline', dark, .023, .042, .0022, 0],
      ['Cream eye arch', eyeCream, .019, .036, .0029, 0],
      ['Small black pupil', dark, .0115, .027, .0036, -.002],
    ] as const) {
      const centerY = side * .041 + shift;
      const baseZ = .027;
      const positions = [frontAt(face, centerY, baseZ) + offset, centerY, baseZ];
      const indices: number[] = [];
      for (let i = 0; i <= 24; i++) {
        const angle = i / 24 * Math.PI;
        const y = centerY + Math.cos(angle) * radius;
        const z = baseZ + Math.sin(angle) * tall;
        positions.push(frontAt(face, y, z) + offset, y, z);
        if (i > 0) indices.push(0, i, i + 1);
      }
      surface(name, head, mat, positions, indices);
    }
  }
  const smile = Array.from({ length: 37 }, (_, i) => {
    const a = Math.PI + i / 36 * Math.PI;
    return [Math.cos(a) * .076, -.027 + Math.sin(a) * .087] as const;
  });
  stitched('Broad closed stitched U smile', head, dark, face, smile, .0065);
  part('Large black button nose', head, nose, [.14, 0, -.018], [.066, .062, .076]);

  const legs = [-1, 1].map((side) => {
    const footX = hipX + (side < 0 ? .024 : -.043);
    const y = side * .105;
    part('Oversized rubber shoe sole', root, sole, [footX + .049, y, .018], [.26, .145, .036]);
    part('Soft oversized golden shoe', root, shoe, [footX + .055, y, .052], [.257, .143, .089]);
    part('Shoe tongue', root, shoe, [footX + .015, y, .086], [.089, .082, .03]);
    for (let i = 0; i < 3; i++) {
      trim('Cream shoe lace', root, white, [footX + .023 + i * .016, y - .031, .103 - i * .004],
        [footX + .023 + i * .016, y + .031, .103 - i * .004], .005);
    }
    const upper = sleeve('Loose tapered khaki thigh', khaki, .43);
    const lower = sleeve('Soft straight trouser leg', khaki, .45);
    part('Trouser cuff', root, seam, [footX, y, .112], [.095, .10, .025]);
    return { side, y, footX, upper, lower };
  });

  const arms = [-1, 1].map((side) => {
    const upper = sleeve('Soft tapered cardigan sleeve', navy, .42);
    const lower = sleeve('Soft tapered cardigan forearm', navy, .39);
    const shoulder = part('Soft shoulder seam', root, navy, [0, 0, 0], [.102, .11, .095]);
    const elbow = part('Soft fabric elbow fold', root, navy, [0, 0, 0], [.073, .076, .073]);
    const cuff = part('Ribbed navy sleeve cuff', root, ribbing, [0, 0, 0], [1, 1, 1], 'cylinder');
    const stripes = [0, 1].map(() => part('Sophomore gold sleeve stripe', root, gold, [0, 0, 0], [1, 1, 1], 'cylinder'));
    const glove = new Entity('White pushing glove');
    root.addChild(glove);
    const radius = options.radius / height;
    part('White glove palm', glove, white, [0, 0, 0], [radius * 2, radius * 2, radius * 2]);
    for (let i = 0; i < 3; i++) {
      part('Rounded glove finger', glove, white, [radius * .18, (i - 1) * radius * .48, radius * .62],
        [radius * 1.15, radius * .49, radius * .9]);
    }
    part('Glove thumb', glove, white, [-radius * .13, -side * radius * .82, -radius * .22],
      [radius * 1.28, radius * .77, radius * .95]);
    return { side, upper, lower, shoulder, elbow, cuff, stripes, glove };
  });

  for (const [name, position, intensity, color] of [
    ['Oski warm key', [1.1, -1.3, 1.9], 2.8, [1, .94, .84]],
    ['Oski cool fill', [.35, 1.1, 1.25], 1.6, [.72, .82, 1]],
    ['Oski golden rim', [-1, .1, 1.5], 2.1, [1, .8, .5]],
  ] as const) {
    const lamp = new Entity(name);
    lamp.addComponent('light', { type: 'omni', color: new Color(...color), intensity, range: height * 3, castShadows: false });
    lamp.setLocalPosition(hipX + position[0], position[1], position[2]);
    root.addChild(lamp);
  }

  const shoulderPoint = new Vec3();
  const elbowPoint = new Vec3();
  const wristPoint = new Vec3();
  const endpoint = new Vec3();
  const startpoint = new Vec3();
  const hipPoint = new Vec3();
  const kneePoint = new Vec3();
  const anklePoint = new Vec3();
  let disposed = false;

  function update(sample: { time: number; handX: number; reach: number; push: number }) {
    if (disposed) return;
    root.enabled = true;
    const reach = Math.min(1, Math.max(0, sample.reach));
    const push = Math.min(1, Math.max(0, sample.push));
    const recoil = sample.time > 3.5 ? Math.sin(Math.min(1, (sample.time - 3.5) / 1.1) * Math.PI) : 0;
    const breathe = Math.sin(sample.time * 2.3) * .002 * (1 - push);
    const lean = 3 * reach + 9 * push - 4 * recoil;
    const crouch = .012 * reach + .018 * push;
    body.setLocalPosition(hipX - .012 * push, 0, .36 - crouch + breathe);
    body.setLocalEulerAngles(0, lean, 0);
    head.setLocalEulerAngles(0, -lean * .4, Math.sin(sample.time * 1.8) * .9 * (1 - push));
    const transform = body.getLocalTransform();
    for (const leg of legs) {
      transform.transformPoint(hipPoint.set(0, leg.side * .085, .015), hipPoint);
      kneePoint.set(leg.footX + .018 + .025 * push, leg.y, .235 - crouch * .45);
      anklePoint.set(leg.footX, leg.y, .105);
      segment(leg.upper, hipPoint, kneePoint, .119, .113);
      segment(leg.lower, kneePoint, anklePoint, .105, .107);
    }
    for (const arm of arms) {
      transform.transformPoint(shoulderPoint.set(-.006, arm.side * .165, .282), shoulderPoint);
      const handY = arm.side * options.handY / height;
      const handZ = options.handZ / height;
      const handX = (sample.handX - options.radius) / height;
      wristPoint.set(handX - options.radius / height * .72, handY, handZ - .006);
      elbowPoint.set(shoulderPoint.x + (wristPoint.x - shoulderPoint.x) * .48 - .025 * (1 - reach),
        shoulderPoint.y + (handY - shoulderPoint.y) * .45 + arm.side * (.042 - .017 * push),
        shoulderPoint.z + (handZ - shoulderPoint.z) * .5 - .09 * (1 - .65 * push));
      segment(arm.upper, shoulderPoint, elbowPoint, .105);
      segment(arm.lower, elbowPoint, wristPoint, .089);
      arm.shoulder.setLocalPosition(shoulderPoint);
      arm.elbow.setLocalPosition(elbowPoint);
      startpoint.lerp(elbowPoint, wristPoint, .85);
      segment(arm.cuff, startpoint, wristPoint, .072);
      for (let i = 0; i < arm.stripes.length; i++) {
        startpoint.lerp(shoulderPoint, elbowPoint, .55 + i * .12);
        endpoint.lerp(shoulderPoint, elbowPoint, .58 + i * .12);
        segment(arm.stripes[i], startpoint, endpoint, .103 - i * .004);
      }
      arm.glove.setLocalPosition(handX, handY, handZ);
    }
  }

  function reset() {
    root.enabled = false;
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    root.destroy();
    for (const mat of materials) mat.destroy();
  }

  reset();
  return { update, reset, dispose };
}
