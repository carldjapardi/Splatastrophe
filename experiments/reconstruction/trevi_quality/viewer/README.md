# Trevi Fountain browser renderer experiment

The current catalog selected `trevi-fountain-surface-5d6d0727226e.sog` (SHA-256
`5d6d0727226e7a2ffe89b4f99c3ce8e1c52121dfc857365ede4333944e221a06`).
The diagnostic loads that exact file with unified WebGL splat rendering on PlayCanvas
2.24.1. The engine tarball matches the SHA-512 in the project lockfile. The gap-fill
source and shader came from the playground. The only wrapper changes are stripping
TypeScript types and loading the shader via local fetch.

Prepare the fixture from this directory. Set `repo` to the Splatastrophe checkout whose
catalog is being audited.

```sh
npm pack playcanvas@2.24.1
tar -xzf playcanvas-2.24.1.tgz
ln -s "$repo/web/public/catalog.json" catalog.json
ln -s "$repo/web/public/models" models
ln -s ../surface surface
```

Run `python serve.py` from this directory. The server binds to 127.0.0.1:4175.
Navigate in the installed Playwright Chromium to each experiment URL, and wait until
the page reads Done. The experiment stores reports and PNGs locally via HTTP.

```text
http://127.0.0.1:4175/?views=front,side,rear,close,distant&samples=15&run=catalog-800
http://127.0.0.1:4175/?width=320&height=240&views=front,side,rear,close,distant&samples=15&run=catalog-320
```

Run `python measure.py out/catalog-800`, `python measure.py out/catalog-320`, and
`python detail.py`. Python analysis requires NumPy and Pillow. The alternate-asset
interface accepts a relative `asset` URL and an optional URL-encoded `camera` JSON
object of catalog camera overrides. The optional `sizes` and `fills` query
parameters take comma-separated lists.

## Results

Camera target [0, 0, 12], distance 45, yaw 3.14159 rad, pitch 0.1 rad, field of view
45 degrees. Orbits rotate by +90 or +180 degrees from front. Close and distant keep
the front camera direction and multiply distance by 0.73 and 1.8. All comparisons
are within a resolution with identical camera, model, and render mode.

| Resolution and view | Additional covered pixels at 0.7 px | Pixels changing by at least 8/255 in any channel |
| --- | ---: | ---: |
| 800 × 600 front | 17 | 104 |
| 800 × 600 side | 0 | 0 |
| 800 × 600 rear | 0 | 0 |
| 800 × 600 close | 0 | 0 |
| 800 × 600 distant | 19 | 58 |
| 320 × 240 front | 72 | 4,020 |
| 320 × 240 side | 32 | 563 |
| 320 × 240 rear | 1 | 3,626 |
| 320 × 240 close | 9 | 47 |
| 320 × 240 distant | 1,248 | 7,442 |

Compared with the engine default 2 px and gap fill disabled throughout. Estimate
pixel opacity as 1 minus the mean 8-bit code-value white-minus-black
difference divided by 255. The hard coverage mask thresholds estimated opacity at
10%. The enclosed-hole calculation labels 4-connected background regions that
do not reach the frame edge. At 320 × 240 and the distant camera, foreground grows
from 6,857 to 8,105 pixels (+18.2%). Of the 1,248 additional foreground pixels,
1,031 lie in previously enclosed holes. The existing gap fill adds 46 foreground
pixels by itself in that view, and 9 pixels on top of reducing the size threshold
to 0.7. Large openings and neutral rear geometry remain visible.

All 60 corresponding 0.7 and 0 PNG pairs are byte-identical. The footprint shader
adds 0.3 to the covariance diagonals and requires that its mean fall below
`minPixelSize² / 8` for the projected-size cull. A cutoff below
`sqrt(8 × 0.3) ≈ 1.549` disables this particular cull. Other rendering filters still
apply.

The renderer identifies as Intel Iris Xe (ADL GT2), ANGLE Vulkan with the Mesa driver,
in Headless Chrome 157. The small distant camera's synchronous draw plus one-pixel
blocking WebGL readback measured p50 0.70 → 0.90 ms and p95 0.80 → 1.19 ms for 2 →
0.7 with gap fill off. Each condition used 15 stationary samples. These numbers
include browser readback and command submission. Isolated GPU timings and animation frame rate remain unevaluated. This browser did not expose the WebGL GPU timer
extension.

Full captures and metrics are in `out/catalog-800` and `out/catalog-320`. The close-up
comparison in `out/catalog-320-distant-detail.png` enlarges a matched crop at 3×
nearest neighbor. The isolated fixture exercises the catalog asset, camera math,
PlayCanvas rendering and the same gap-fill pass. The scratch production-route check separately verified orbit, earthquake, resets, and switching.

## Trained 2DGS browser compatibility

The separate thumbnail pilot produced a 64,000-surfel PLY with SHA-256
`730a439d58d7374fecde77b33fd92ac14ba6513f65d295bb2f82bf29177aae5b`.
The local symlink `trevi-thumbnail-2dgs-browser.ply` points to this output. Pass it as
`asset` with the URL-encoded camera JSON `{"rotationX":-90,"target":[0,8,0],"distance":10,"yaw":-1.5707963267948966,"pitch":0.04}`.
Use `views=front,close,distant,rear&sizes=0&fills=0&samples=15`. Run with
`twoDimensional=1&run=2dgs-disks` and without that switch using `run=2dgs-thin-3d`.
The native disk mode uses PlayCanvas' oriented disk draw path. The thin-3D mode
uses the same export with the standard projected covariance shader. Run
`python compare_2dgs.py` to compare matching frames. See
`out/2dgs-browser-comparison.jpg` and `out/2dgs-browser-metrics.json`.
The forward faces are recognizable. The distant view exposes background and
floating disks, and the rear view shows no coherent architectural surface.
