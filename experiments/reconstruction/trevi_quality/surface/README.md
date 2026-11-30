# Trevi Fountain surface sampling and width experiments

The source is Miguel Bandera’s [Fontana di Trevi photogrammetry scan](https://sketchfab.com/3d-models/fontana-di-trevi-photogrammetry-scan-60b0cdcb08e04d779dbe9c98da17185f), distributed as a CC BY 4.0 GLB in Objaverse 1.0. The scan includes a baked color atlas but does not include registered photographs or an upstream split. Coordinates are native and uncalibrated. The controls use the historical Z-up transform and original filtering, with the atlas sampled bilinearly at each splat in every A/B arm. The current catalog composite separately includes Wilfredor’s registered façade photo, Rome survey geometry and additional street and roof imagery.

## Results

At 500,000 native samples, deterministic Poisson disk spacing reduced nearest-neighbor CV from 0.522 to 0.0866 and the distance from 250,000 independently area-random probes to the closest center from 0.05872 to 0.03994 scene units at p95. The fixed-radius Poisson variant evenly samples the same 1,329,781 triangles from the 1,887.83 square-unit crop. Both local-width variants use tangent-compatible neighbors. The guarded version additionally narrows only the tangential footprint near exact-coordinate-welded open edges. Its sample centers, normals, thicknesses and colors match unguarded local Poisson.

The native close camera uses the PlayCanvas 2.24.1 unified SOG path at 800 × 600, minPixelSize 0 and fill off. A two-pixel erosion of rasterized source triangle support defines the measured interior. A two-pixel erosion of enclosed source-mask voids defines the hole cores. These voids include scan omissions in the basin and stonework.

| Native variant | Splats | Interior pixels below 90% alpha (of 261,625) | Hole-core pixels at or above 50% alpha (of 11,084) |
|---|---:|---:|---:|
| Area random | 500,000 | 12,487 | 23 |
| Fixed radius Poisson | 500,000 | 148 | 28 |
| Poisson with local tangent widths | 500,000 | 7 | 37 |
| Poisson with guarded local tangent widths | 500,000 | 13 | 27 |
| Random plus Westmount infill | 687,296 | 1,991 | 311 |

In the central arch recess all 1,482 interior pixels stay on the native surface. The area-random median RGB is [82,64,49], and the guarded Poisson median is [83,65,49]. The façade seam kept its source-mask void while its supported interior rose from 293 below 90% alpha to zero. The Westmount-style midpoint method added 187,296 particles, including 717 whose centers are certified more than 0.04 native scene units from every retained source triangle. The native guarded candidate leaves the scan’s original missing faces visible. The later Palazzo, roof, and basin repairs belong to the catalog composite.

The width-only composite edit changes the two quantized tangent labels of 95 of the original 2,173,359 splats by 11.3–12.5%. All ZIP payloads outside the scale texture are byte-identical, and the texture’s normal scale and all other points’ labels are unchanged. It uses the current SOG as input and keeps its reconstructed water and additional exterior. In the two selected tight views, measured interior pixels below 90% alpha decreased from 118 to 50 around the fountain seam and 60 to 39 at the basin rim. At a held-out tightly framed arch view the count changed from 303 to 290. The close overview changed from one to zero, and four pixels changed by at least 8 RGB levels. Hole core counts at 50% alpha were identical in all four comparisons. The effect is too localized to justify a catalog replacement.

## Reproduce

Place this directory beside the local diagnostic `viewer/` directory. The browser control uses `viewer/diagnostic.mjs` with the existing catalog view logic. Work from the repository root and add it to Python's module path. Required Python packages are NumPy 2.4.6, SciPy 1.17.1, trimesh and Pillow 11.3.0. The experiment used a fresh `uv` environment with those packages available. The packer is `@playcanvas/splat-transform@3.12.0`.

```sh
surface=/tmp/splatastrophe-trevi-quality/surface
export PYTHONPATH="$PWD"
curl -fL https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-130/60b0cdcb08e04d779dbe9c98da17185f.glb -o "$surface/trevi-bandera.glb"
sha256sum "$surface/trevi-bandera.glb"
# Expected: dd8fb5e1d29c1f32a28915e43f8e5156f87c8715f6a5065aa8cd7b98ff954388
npm --prefix "$surface" install @playcanvas/splat-transform@3.12.0
python -m experiments.reconstruction.surface_landmarks.sample_glb "$surface/trevi-bandera.glb" "$surface/historical-random.ply" --min -14.3 -17 -7.5 --max 15.2 17 17.6 --max-edge .35
sha256sum "$surface/historical-random.ply"
# Expected: 994e39de1168d826592471bb18395ad5f0dc59880462f83b12ba5d09850e8032
python "$surface/compare_sampling.py" "$surface/trevi-bandera.glb" "$surface"
python "$surface/guard_open_edges.py"
python "$surface/certify_midpoints.py"
for variant in random poisson poisson-local poisson-guarded westmount-infill; do
  "$surface/node_modules/.bin/splat-transform" --gpu cpu --sog-version 2 "$surface/native-$variant.ply" "$surface/native-$variant.sog"
done
c++ -O3 -std=c++17 "$surface/raster_support.cpp" -o "$surface/raster_support"
```

Serve the fixture at `http://127.0.0.1:4175/`, with `viewer/surface` symlinked to `../surface`. For each variant load `/?asset=surface/native-$variant.sog&views=front,close,side&sizes=0&fills=0&samples=1&run=native-$variant`; wait for its `viewer/out/native-$variant/render.json`. Capture the catalog baseline at `/?views=front,close,side&sizes=0,0.7,2&fills=0&samples=1&run=catalog-800`. Load the baseline tight-view URLs from `detail-urls.tsv`. Their stored `render.json` records the fixed camera presets.

```sh
viewer="$surface/../viewer"
python "$surface/mesh_support.py" "$surface/trevi-bandera.glb" "$viewer/out/catalog-800/render.json" "$surface/masks"
for region in fountain-seam basin-rim arch; do
  label="current-detail-$region"
  python "$surface/mesh_support.py" "$surface/trevi-bandera.glb" "$viewer/out/$label/render.json" "$surface/masks/$label"
done
python "$surface/measure_native.py"
python "$surface/current_probe.py"
current=web/public/models/trevi-fountain-surface-5d6d0727226e.sog
"$surface/node_modules/.bin/splat-transform" --gpu cpu "$current" "$surface/current-decoded.ply"
python "$surface/patch_current_widths.py" "$current" "$surface/current-decoded.ply" "$viewer/out" "$surface/masks" "$surface/current-tangent-patch.sog"
# Load each browser URL in patch-urls.tsv and wait for all captures.
python "$surface/measure_current_patch.py"
```

The browser computes alpha from matched black and white background captures. The software rasterizer only defines native source support; PlayCanvas renders the Gaussian assets. Results measure the original mesh and a small set of current local views. Whole-building photogrammetric accuracy, backside geometry, and mobile performance remain unevaluated.
