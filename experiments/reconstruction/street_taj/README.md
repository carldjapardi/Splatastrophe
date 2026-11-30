# Registered façade detail

The records describe photo transfers to the existing Taj Mahal, Westmount City Hall, Reichstag and Tōdai-ji Gaussian assets. Each record identifies the original SOG by SHA-256, the pinhole poses, source image fingerprints, normalized image polygons, correction strength and candidate digest. The SOG retains the original splat positions, scales, rotations, opacity, order and color codebook.

Source photographs remain in the acquisition workspace. The per-camera comparisons and image-region metrics are included in the JSON files.

## Reproduction

Run the following command with Python, NumPy, SciPy, OpenCV and Pillow. The acquisition directory contains the source paths recorded under each patch. The render directory contains the zero-iteration Spirula baseline PNGs at the recorded cameras. The replay checks every input fingerprint and verifies the final SOG. Supply a separate destination file.

```sh
python experiments/reconstruction/street_taj/replay.py \
  experiments/reconstruction/street_taj/taj-mahal.json \
  web/public/models/taj-mahal-surface-a40357ccd4aa.sog \
  /tmp /tmp/street-taj-catalog/baseline /tmp/replayed-taj.sog \
  --support-renders /tmp/street-taj-catalog/support-baseline
```

For Westmount use `westmount-city-hall.json` and `westmount-registered`. For the Reichstag use `reichstag.json` and `reich-refined`. For Tōdai-ji use `nara-temple.json` and `nara-fitted`. All three use the same argument order and omit the Taj support directory.

The registered cameras use OpenCV coordinates with X pointing right, Y down and Z forward. A pose maps world positions into the camera by applying its Rodrigues rotation and adding `tvec`. The source crops use pinhole projection. Pixel coordinates scale with the input image dimensions. Spirula 3dgs rendered the decoded SOGs with zero iterations, scene center set to none, evaluation alignment disabled, and a cap of three million splats.

## Interpretation

The Taj transfer keeps the sign and amplitude of a Street View detail correction only where it is corroborated by the 27 original training photographs. The north portal remains soft. The Westmount transfer targets the front clock tower and adjoining window bay. Four nearby cameras show measurable detail gains, with mixed RGB PSNR. The Reichstag transfer is limited to two measured wall volumes on its north and south elevations. Recesses and oblique views retain registration and surface errors. The Tōdai-ji transfer uses the west upper roof visible from Daibutsu-ike pond. A second camera verifies the broad tone and detail error. Individual tile-phase correlation remains weak. Each comparison uses the same camera before and after the change.

Restore the three native-resolution pond crops using the project’s Street View credentials with `PYTHONPATH=. python experiments/reconstruction/street_taj/restore_pond.py /tmp/photo-catalog/nara-temple-second`. The script checks the capture month, heading, dimensions and camera position before requesting the roof tiles.
