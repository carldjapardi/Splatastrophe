# Trevi Fountain reconstruction quality pilot

The pilot compares the catalog SOG, a matched re-export of the original Bandera mesh, exposure-weighted photo fusion, and three trained splat models. The pilot tested a 0.7 px viewer cutoff on Trevi, and the [catalog rollout](../../../docs/IMPLEMENTATION_PLAN.md) applied it to every reconstructed landmark. The existing Trevi asset includes separate Palazzo Poli, roof, and basin work. The experiment belongs to the scope of [Splatastrophe issue #63](https://github.com/carldjapardi/Splatastrophe/issues/63).

## Findings

| Experiment | Measured outcome | Use |
| --- | --- | --- |
| Current catalog renderer | At 320 × 240 and 1.8× the normal orbit distance, alpha coverage rises from 6,857 to 8,105 pixels when the cutoff changes from 2 to 0.7 px. The existing screen-space fill adds 46 pixels at 2 px. At 800 × 600, lowering the cutoff adds at most 19 covered pixels in the tested views. | The isolated viewer patch addresses distance-dependent patchiness. |
| Matched source mesh | At the same 500,000-splat count, guarded Poisson sampling reduces interior pixels below 90% alpha from 12,487 to 13 of 261,625 in a close camera. Source-hole core pixels reaching 50% alpha change from 23 to 27 of 11,084. | Use for the next native-mesh export. |
| Current composite width edit | Adjusting tangent widths on 95 of 2,173,359 splats reduces two close seam and rim deficits from 118 to 50 and 60 to 39 pixels. Four close-overview pixels change by at least eight 8-bit RGB levels. | Treat as a local comparator. |
| Registered camera coverage | All 1,689 PhotoTourism training cameras sit on the front half of the landmark. The largest azimuth gap around the façade target is 260.35°. The 19 official test cameras also sit on the front half. | Seek overlapping elevated, side, and rear images or use credited geometry with per-region provenance. |
| Fixed-geometry RGB fusion | Across 193,186 common scored thumbnail pixels, weighting by visibility and correcting exposure changes MAE from 28.61 to 28.47 / 255. PSNR stays near 16.90 dB. | Keep the uniform color baseline for this geometry until a larger gain is reproducible. |
| Trained 2DGS | Over the 19 official held-out thumbnails, regularized 2DGS scores 16.31 dB and .602 SSIM. Matched RGB-only 3DGS scores 16.37 dB and .589. Regularized 2DGS has lower median relative depth error than both RGB-only controls on four PatchMatch views. Three of the four cameras were omitted from the pilot RGB training. | Keep the mesh and browser proof as a frontal experiment. The rear orbit breaks up and the extracted mesh has 14,103 boundary edges. |

The surface support masks come from triangle rasterization. The color fusion experiment and learned models use the public PhotoTourism archive's sparse geometry and calibrated thumbnails. The sparse cloud has upstream all-view provenance. PatchMatch photometric depth comes from the same capture and provides a geometry proxy in uncalibrated scene units. Depth maps were reserved from all model losses. Survey-scale accuracy remains unevaluated. The browser opacity and coverage figures use matched black and white frames. The isolated timing uses Intel Iris Xe, ANGLE Vulkan, and 15 stationary samples per measured condition.

## Run

The experiment directories `viewer`, `surface`, and `2dgs` use the exact source and command instructions in their READMEs. Prepare them under one scratch folder. The surface scripts reuse existing project modules via the repository on `PYTHONPATH`. The browser fixture uses the project’s exact catalog and models and PlayCanvas 2.24.1. The original Trevi-only test patch is archived in `viewer/trevi-cutoff.patch`.

Run the camera audit and fixed-geometry appearance comparison from a Python environment with NumPy, SciPy, Pillow, plyfile, and Numba. Use the NerfBaselines bundle, cloud, and TSV verified by `2dgs/source.sha256`.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python numpy==2.5.5 scipy==1.18.1 pillow==13.0.0 plyfile==1.1.5 numba==0.68.1
.venv/bin/python coverage/audit_coverage.py 2dgs/nbv.json 2dgs/nbv.ply 2dgs/trevi.tsv coverage/out
OPENBLAS_NUM_THREADS=2 .venv/bin/python coverage/audit_appearance.py 2dgs/nbv.json coverage/out/sparse-visibility.npz coverage/out
```

To reproduce the PatchMatch comparison, obtain a bounded prefix of the public IMC-PT Trevi archive. The first 22,224,036 bytes cover the four complete calibration-matched maps tested here. Run the evaluation from the 2DGS training directory so that the camera loader uses the same filenames and Python environment.

```sh
curl --fail --location --range 0-22224035 \
  https://www.cs.ubc.ca/research/kmyi_data/imw2020/TrainingData/trevi_fountain.tar.gz \
  --output imc-trevi-prefix.gz
cd 2dgs
PYTHONPATH="$PWD" .venv/bin/python ../coverage/audit_depth.py \
  ../imc-trevi-prefix.gz ../coverage/out \
  trevi-thumbnail-2dgs.npz 3dgs-checkpoint.npz 2dgs-rgb-checkpoint.npz
```

The raw photos and the depth archive stay outside Git. The included records and illustrated outputs identify the exact source, sample, split, model settings, resolution, and checksums used in each test.
