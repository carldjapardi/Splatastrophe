# Florence, 2026-11-29

The earlier visual hull intersected incompatible camera masks and trimmed the lowered arm and a foot. The repaired hull uses 28 retained training cameras and 18 newly localized Wikimedia Commons photographs. Additional cameras required at least 22 pose inliers and median reprojection error of at most 2.2 pixels. The original five photographer-held-out masks remain fixed.

Extract the existing street_taj/david-reconstruction-replay.tgz into a capture directory. Restore the credited training photographs at their registered pixel sizes and paths under train/images. Extract additional-masks.tgz at the same root. For the additional images, prefer the Commons thumbnail, fall back to the original, apply EXIF orientation, convert to RGB, thumbnail within 1152 × 1152 and save JPEG at quality 95 using Pillow. additional-sources.json lists the 18 new image hashes and licenses. frames.json contains the calibrated cameras, image sizes and split used for this repair. Run from the repository root with NumPy, SciPy, OpenCV and scikit-image installed.

    python -m experiments.reconstruction.david_repair.rebuild CAPTURE david.ply
    splat-transform david.ply --gpu cpu --sog-version 2 david.sog

Measured silhouette intersection over union on reserved images 022, 051, 052, 053 and 077 improved from 0.734, 0.771, 0.751, 0.792 and 0.820 to 0.781, 0.821, 0.878, 0.935 and 0.927 respectively. Silhouettes do not measure the depth of marble relief or individual fingers.
