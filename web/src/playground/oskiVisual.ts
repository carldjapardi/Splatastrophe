import { Color, Entity, Quat, StandardMaterial, Vec3 } from 'playcanvas';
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

  function material(name: string, color: [number, number, number], gloss = 12) {
    const result = new StandardMaterial();
    result.name = name;
    result.diffuse.set(...color);
    result.emissive.set(color[0] * .16, color[1] * .16, color[2] * .16);
    result.specular.set(.15, .13, .1);
    result.shininess = gloss;
    result.update();
    materials.push(result);
    return result;
  }

  const fur = material('Honey golden fur', [.73, .40, .115]);
  const muzzle = material('Golden cream muzzle', [.95, .69, .32]);
  const earInner = material('Velvet brown inner ears', [.36, .17, .065]);
  const dark = material('Chocolate nose and grin', [.12, .055, .027], 30);
  const navy = material('Berkeley navy wool', [.045, .10, .23]);
  const ribbing = material('Navy cardigan ribbing', [.06, .14, .28]);
  const gold = material('California gold trim', [1, .69, .12], 20);
  const khaki = material('Warm khaki trousers', [.59, .46, .29]);
  const seam = material('Khaki seams', [.40, .30, .18]);
  const white = material('Ivory cotton gloves', [.98, .95, .84]);
  const tooth = material('White buck teeth', [1, .99, .94], 35);
  const sole = material('Honey rubber soles', [.40, .23, .075]);
  const pink = material('Warm smile', [.62, .25, .17]);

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

  const body = new Entity('Oski planted hip pivot');
  root.addChild(body);
  body.setLocalPosition(hipX, 0, .36);
  part('Generous cardigan belly', body, navy, [.012, 0, .15], [.285, .325, .36]);
  part('Cardigan shoulders', body, navy, [-.012, 0, .285], [.235, .36, .13]);
  part('Ribbed cardigan hem', body, ribbing, [.005, 0, .005], [.27, .305, .055]);
  part('Gold hem piping', body, gold, [.009, 0, .016], [.272, .308, .013]);
  part('White shirt at neck', body, white, [.061, 0, .292], [.115, .137, .095]);
  for (const side of [-1, 1]) {
    trim('Gold V-neck edge', body, gold, [.084, side * .072, .326], [.145, 0, .23], .014);
    const lapel = part('Folded cardigan lapel', body, ribbing, [.106, side * .05, .292], [.038, .057, .09], 'box');
    lapel.setLocalEulerAngles(side * -25, 12, 0);
    trim('Pocket welt', body, gold, [.126, side * .07, .1], [.102, side * .124, .107], .009);
  }
  trim('Cardigan gold placket', body, gold, [.15, 0, .23], [.127, 0, .025], .016);
  for (let i = 0; i < 4; i++) {
    part('Brass cardigan button', body, gold, [.151 - i * .006, -.019, .205 - i * .05], [.014, .014, .014]);
  }
  for (let i = 0; i < 12; i++) {
    const a = (.22 + i / 12 * 1.56) * Math.PI;
    const b = (.22 + (i + 1) / 12 * 1.56) * Math.PI;
    trim('Varsity gold C', body, gold,
      [.137, -.084 + .027 * Math.cos(a), .222 + .035 * Math.sin(a)],
      [.137, -.084 + .027 * Math.cos(b), .222 + .035 * Math.sin(b)], .011);
  }

  part('Bear neck', body, fur, [0, 0, .345], [.16, .18, .11]);
  const head = new Entity('Oski expressive head');
  body.addChild(head);
  head.setLocalPosition(-.005, 0, .47);
  part('Sculpted bear head', head, fur, [0, 0, .005], [.285, .314, .282]);
  part('Broad bear jaw', head, fur, [.037, 0, -.065], [.25, .275, .16]);
  for (const side of [-1, 1]) {
    part('Round bear ear', head, fur, [-.02, side * .135, .115], [.092, .105, .1]);
    part('Inset brown ear', head, earInner, [.023, side * .143, .117], [.018, .064, .061]);
    part('Honey cheek', head, muzzle, [.123, side * .075, -.032], [.125, .119, .1]);
    part('Wide ivory eye', head, tooth, [.121, side * .069, .058], [.046, .067, .079]);
    part('Chocolate pupil', head, dark, [.144, side * .065, .058], [.023, .032, .044]);
    part('Eye catchlight', head, tooth, [.155, side * .065 - .007, .071], [.007, .01, .012]);
    const brow = part('Raised expressive brow', head, earInner, [.119, side * .071, .108], [.042, .075, .022]);
    brow.setLocalEulerAngles(side * 11, 0, 0);
  }
  part('Open goofy grin', head, dark, [.145, 0, -.067], [.06, .177, .085]);
  part('Warm lower lip', head, pink, [.174, 0, -.09], [.015, .092, .019]);
  part('Protruding golden snout', head, muzzle, [.148, 0, -.006], [.153, .15, .09]);
  part('Wide velvet nose', head, dark, [.222, 0, .018], [.055, .09, .047]);
  part('Nose soft highlight', head, earInner, [.247, -.012, .027], [.007, .033, .009]);
  for (const side of [-1, 1]) {
    const buck = part('Oski front tooth', head, tooth, [.185, side * .022, -.058], [.025, .039, .049], 'box');
    buck.setLocalEulerAngles(side * 4, -5, 0);
    part('Smile dimple', head, dark, [.157, side * .086, -.047], [.016, .018, .021]);
  }

  const legs = [-1, 1].map((side) => {
    const footX = hipX + (side < 0 ? .024 : -.043);
    const y = side * .105;
    part('Oversized rubber shoe sole', root, sole, [footX + .049, y, .018], [.26, .145, .036]);
    part('Enormous golden shoe', root, gold, [footX + .055, y, .052], [.267, .147, .089]);
    part('Rounded golden shoe toe', root, muzzle, [footX + .137, y, .052], [.11, .132, .074]);
    part('Shoe tongue', root, fur, [footX + .015, y, .09], [.089, .082, .034]);
    for (let i = 0; i < 3; i++) {
      trim('Cream shoe lace', root, white, [footX + .023 + i * .016, y - .031, .103 - i * .004],
        [footX + .023 + i * .016, y + .031, .103 - i * .004], .005);
    }
    const upper = part('Khaki trouser thigh', root, khaki, [0, 0, 0], [1, 1, 1], 'cylinder');
    const lower = part('Khaki trouser shin', root, khaki, [0, 0, 0], [1, 1, 1], 'cylinder');
    const knee = part('Rounded trouser knee', root, khaki, [0, 0, 0], [.102, .102, .102]);
    part('Trouser cuff', root, seam, [footX, y, .112], [.09, .095, .03]);
    return { side, y, footX, upper, lower, knee };
  });

  const arms = [-1, 1].map((side) => {
    const upper = part('Navy cardigan upper sleeve', root, navy, [0, 0, 0], [1, 1, 1], 'cylinder');
    const lower = part('Navy cardigan forearm', root, navy, [0, 0, 0], [1, 1, 1], 'cylinder');
    const shoulder = part('Soft shoulder seam', root, navy, [0, 0, 0], [.113, .113, .113]);
    const elbow = part('Rounded sleeve elbow', root, navy, [0, 0, 0], [.087, .087, .087]);
    const cuff = part('Gold sleeve cuff', root, gold, [0, 0, 0], [1, 1, 1], 'cylinder');
    const stripes = [0, 1].map(() => part('Sophomore gold sleeve stripe', root, gold, [0, 0, 0], [1, 1, 1], 'cylinder'));
    const glove = new Entity('White pushing glove');
    root.addChild(glove);
    const radius = options.radius / height;
    part('White glove palm', glove, white, [0, 0, 0], [radius * 2, radius * 2, radius * 2]);
    for (let i = 0; i < 3; i++) {
      part('Rounded glove finger', glove, tooth, [radius * .18, (i - 1) * radius * .48, radius * .62],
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
      segment(leg.upper, hipPoint, kneePoint, .112, .105);
      segment(leg.lower, kneePoint, anklePoint, .09, .095);
      leg.knee.setLocalPosition(kneePoint);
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
      segment(arm.upper, shoulderPoint, elbowPoint, .095);
      segment(arm.lower, elbowPoint, wristPoint, .077);
      arm.shoulder.setLocalPosition(shoulderPoint);
      arm.elbow.setLocalPosition(elbowPoint);
      startpoint.lerp(elbowPoint, wristPoint, .85);
      segment(arm.cuff, startpoint, wristPoint, .082);
      for (let i = 0; i < arm.stripes.length; i++) {
        startpoint.lerp(shoulderPoint, elbowPoint, .64 + i * .14);
        endpoint.lerp(shoulderPoint, elbowPoint, .70 + i * .14);
        segment(arm.stripes[i], startpoint, endpoint, .098);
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
