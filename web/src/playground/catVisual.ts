import { Asset, Entity, Quat } from 'playcanvas';
import type { Application } from 'playcanvas';
import type { CatPlan, GiantCatModel } from './catSwipe';

/** Loads the giant cat's splat metadata (experiments/giant_cat/build_cat_assets.py). */
export async function loadGiantCatModel(signal?: AbortSignal): Promise<GiantCatModel> {
  const response = await fetch(`${import.meta.env.BASE_URL}models/giant-cat.json`, { signal });
  if (!response.ok) throw new Error(`Giant cat download failed (HTTP ${response.status})`);
  return response.json() as Promise<GiantCatModel>;
}

function loadSplat(app: Application, name: string, path: string) {
  const asset = new Asset(name, 'gsplat', { url: `${import.meta.env.BASE_URL}${path}` });
  app.assets.add(asset);
  return new Promise<Asset>((resolve, reject) => {
    asset.once('load', () => resolve(asset));
    asset.once('error', (error: unknown) => reject(error instanceof Error ? error : new Error(String(error))));
    app.assets.load(asset);
  });
}

/**
 * Splat cat beside the building: a static body and a right forearm that pivots at the elbow.
 * `base` is the physics frame's origin in the scene (motion base plus the ground top).
 */
export async function createCatVisual(app: Application, model: GiantCatModel, base: readonly [number, number, number]) {
  const [bodyAsset, pawAsset] = await Promise.all([
    loadSplat(app, 'Giant cat', model.assets.body),
    loadSplat(app, 'Giant cat paw', model.assets.paw),
  ]);
  const root = new Entity('Giant cat');
  const body = new Entity('Giant cat body');
  body.addComponent('gsplat', { asset: bodyAsset });
  root.addChild(body);
  const elbow = new Entity('Giant cat elbow');
  elbow.setLocalPosition(...model.elbow);
  const paw = new Entity('Giant cat forearm');
  paw.addComponent('gsplat', { asset: pawAsset });
  paw.setLocalPosition(-model.elbow[0], -model.elbow[1], -model.elbow[2]);
  elbow.addChild(paw);
  root.addChild(elbow);
  root.enabled = false;
  app.root.addChild(root);
  const rotation = new Quat();
  let disposed = false;

  return {
    place(plan: CatPlan) {
      root.setLocalPosition(base[0] + plan.origin[0], base[1] + plan.origin[1], base[2] + plan.origin[2]);
      root.setLocalRotation(rotation.set(...plan.rotation));
      root.setLocalScale(plan.size, plan.size, plan.size);
      root.enabled = true;
    },
    /** Forearm rotation in the cat's own frame (catSwipe.sampleCatPaw). */
    update(forearm: readonly [number, number, number, number]) {
      elbow.setLocalRotation(rotation.set(...forearm));
    },
    reset() {
      root.enabled = false;
      elbow.setLocalRotation(Quat.IDENTITY);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      root.destroy();
      for (const asset of [bodyAsset, pawAsset]) {
        app.assets.remove(asset);
        asset.unload();
      }
    },
  };
}
