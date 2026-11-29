# Clock Tower detection audit

The two Grounding DINO Tiny prompts use the same input frames. The scoring script evaluates the clock dials using approximate boxes drawn before inference. Other part names in the multi-part prompt have no annotation and are counted only for inspection.

- Use the `7-Clock-Tower.zip` original JPEGs from [Heritage3DMtl v3](https://doi.org/10.5281/zenodo.17063337), distributed under CC BY 4.0. `clock-dino-references.json` maps the 12 reserved source photos to the reconstruction's evaluation split and records their calibrated azimuths. Apply EXIF orientation, convert to RGB, resize with Pillow's default thumbnail filter to 1600 × 1200 and save as `frames/photo-<two-digit sector>.jpg` at quality 94, with the original background.
- Export the eight 720 × 960 orbit frames of the photo-surface candidate used in the [prior semantic-parts audit](../2026-11-28-clock-tower-part-audit.json). Convert to RGB, save as `frames/render-00.jpg` through `frames/render-07.jpg` at quality 96. The odd-numbered directions have existing dial boxes and are included in the score.
- Use the [Grounding DINO Tiny snapshot](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71), Transformers 4.51.3, PyTorch 2.6.0+cu124, and torchvision 0.21.0+cu124. Keep the checkpoint outside Git.

Run on a Linux host with one visible CUDA device and the pinned model at `$MODEL_SNAPSHOT`.

```sh
python run_clock_dino.py "$MODEL_SNAPSHOT" frames predictions.json
python score_clock_dino.py predictions.json clock-dino-references.json scores.json
```

For OCF, place the inference script, the `frames` directory, a `pinned-model-path` file holding the model directory, and a `deps.tgz` archive holding a `deps/` directory under the experiment root. Install Transformers 4.51.3 and NumPy 1.26.4 into that dependency directory with `pip install --target`. Keep PyTorch and torchvision in the base Python environment. Submit `eval.sbatch` with the experiment root and that Python path as arguments.
