# Trevi Fountain 2D Gaussian Splatting pilot

The pilot trained oriented disks from real Trevi Fountain photographs using the CUDA rasterization_2dgs implementation in gsplat 1.5.3. This is a fixed-capacity, thumbnail-resolution experiment. The camera frame is the original sparse reconstruction’s frame, in uncalibrated units. The frontal fountain is recognizable in the browser. The street faces, roof and rear have no adequate photographic coverage in this split.

## Inputs

The training targets are the JPEG thumbnails embedded in the public [NerfBaselines Photo Tourism viewer export](https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/tree/main/phototourism). The 580,673-point sparse PLY and per-camera poses and intrinsics come from the same release. [The exporter](https://github.com/nerfbaselines/nerfbaselines/blob/main/nerfbaselines/viewer/_static.py) samples every s-th pixel beginning at zero, where s = max(1, min(width // 96, height // 96)). The pilot asserts both thumbnail dimensions match the stride rule, rescales the focal lengths and applies the half-pixel principal point correction for gsplat. JPEG training images have 96–127 pixels on the short side, while the 19 test images have 97–112. Pose matrices are camera-to-world OpenCV transforms. Images retain original photographer rights. The checkpoint and meshes describe PhotoTourism only. The browser catalog keeps a separate Via Poli and rear-wall model.

All 1,689 train names and 19 test names match the [official NeRF-W Trevi TSV](https://nerf-w.github.io/data/selected_images/trevi.tsv). Sort the official train filenames, reserve every tenth starting at index 9 for project validation, then sample 240 from the 1,521 eligible names without replacement using NumPy seed 63. The sorted 240 are in train-names.txt. Evaluate all 19 official test images once per recorded state, with no appearance adaptation. Original sparse SfM geometry and point colors have all-view provenance, including potential contributions from held-out cameras. Input hashes are in source.sha256.

## Method

Sample 64,000 sparse points inside coordinate-wise 0.1–99.9 percentiles. Initialize disk axes by ten-neighbor PCA, radii by the fourth neighbor distance and color by sparse RGB. Optimize positions, rotations, two log-radii, color and opacity with Adam for 2,400 steps. Each training image appears once per shuffled epoch. The image objective uses full-frame RGB L1 and black background. Starting at step 401 the regularized 2D model adds 0.015 times normal consistency loss and 0.001 times gsplat's depth-distortion term. Both terms derive from rendered depths and normals. Ground-truth depth and normal maps play no role in training. All models use one fixed population and DC color, with no densification, appearance embeddings or background model. Learning rates and parameter activations are explicit in pilot.py. The method uses [gsplat's CUDA disk rasterizer](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3) based on [2D Gaussian Splatting](https://surfsplatting.github.io/).

One control disables both 2DGS geometry losses. Another uses gsplat's 3D covariance rasterizer with the same RGB objective, initialization, sample order and optimizer. The 3D model optimizes a third log-radius initialized at one tenth of the first radius. The mean metric is an equal-weight average over all 19 full thumbnails in sRGB, with 1.0 as peak signal. SSIM uses scikit-image’s per-channel 7×7 uniform-window implementation. Project full-resolution metrics and the appearance-adapted NeRF-W protocol use different targets.

## Reproduce

Run these commands in an isolated local scratch directory on Linux with an NVIDIA GPU. Copy pilot.py, control.py, mesh.py, mesh_topology.py, requirements-frozen.txt and source.sha256 there first. This run used CPython 3.10.20, PyTorch 2.4.1+cu121, an RTX 3050 Laptop GPU and the official gsplat 1.5.3+pt24cu121 cp310 wheel. Training can differ slightly between runs due to CUDA atomic reductions.

```sh
curl -fL https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/main/phototourism/trevi-fountain-nbv.json -o nbv.json
curl -fL https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/main/phototourism/trevi-fountain-pointcloud.ply -o nbv.ply
curl -fL https://nerf-w.github.io/data/selected_images/trevi.tsv -o trevi.tsv
sha256sum -c source.sha256
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match -r requirements-frozen.txt
.venv/bin/python pilot.py
.venv/bin/python control.py 3dgs
.venv/bin/python control.py 2dgs-rgb
OPENBLAS_NUM_THREADS=2 .venv/bin/python mesh.py
.venv/bin/python mesh_topology.py
```

## Geometry and browser

trevi-thumbnail-2dgs.npz stores positions, WXYZ quaternions, two log-scales, opacity logits and RGB logits. The 2dgs-rgb-checkpoint.npz follows the same schema. The 3dgs-checkpoint.npz adds third_logscale. The browser PLY keeps disk tangents on the local XY axes, retains learned quaternions and adds the log of 0.015 times the smaller tangent radius on the third axis for conventional 3DGS loaders. Use app.scene.gsplat.twoDimensional = true for PlayCanvas native oriented-disk rendering. The browser agent verified both native disks and thin volumes at 800×600. Paired views are in ../viewer/out/2dgs-browser-comparison.jpg. The front is soft; the distant view contains background floaters and the reverse view breaks into streaks.

mesh.py fuses 80 training-view median-depth renders using an opacity threshold of 0.70. Voxels are 0.10 reconstruction units and truncation is 0.30 units. Marching cubes extracts an isosurface inside a supported band with at least three depths per neighborhood voxel. The bounded region spans x=[-8,8], y=[-5,4], z=[3.5,13.5]. trevi-depth-mesh.ply has 52,739 vertices and 91,413 triangles. Of 683 connected components, the largest contains 83,885 triangles (91.8%). Its 14,103 boundary edges are evidence that the full extracted mesh is open. This geometry test measures export viability. The available bundle uses uncalibrated scene units. The separate geometry report compares four depth maps from the same capture.

## Results

| Training | Initial PSNR | Trained PSNR | Trained SSIM |
|---|---:|---:|---:|
| 2DGS, depth and normal regularizers | 11.123 | 16.311 | 0.6017 |
| 2DGS, RGB only | 11.123 | 16.262 | 0.5981 |
| 3DGS, RGB only | 11.190 | 16.365 | 0.5891 |

Regularized 2DGS used 23.0 seconds from initial evaluation through training and final evaluation; the peak PyTorch allocation was 99.8 MB. This excludes dataset preparation, CUDA context/driver allocations and dependency installation. Each model was trained once for its saved checkpoint. The full-resolution quality ranking remains unevaluated. Per-image measurements are in results.json, 3dgs-control.json, 2dgs-rgb-control.json and mesh-eval.json. No paid compute was used.
