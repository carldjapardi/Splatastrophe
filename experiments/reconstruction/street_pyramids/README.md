# Dimensioned pyramid candidates

Khufu uses a 230.34 m square base, a 146.5 m projected original apex, and a 138.5 m truncated profile. Its 203 equal-height courses approximate the irregular surviving stonework. El Castillo uses a 55.5 m base, nine terraces rising 24 m, four 91-step stairways, and a 6 m summit temple. Widths of the stairs, railings and temple and the 16.5° site rotation are fit approximations. The model includes no interior survey. Each results file identifies the measurement sources and the cameras used.

Each elevation is textured from its own Google-attributed Street View observation under the project owner's confirmed reuse permission. The 2013 south Giza panorama includes the former boat museum. A second southwest observation and same-face stone fill cover that occlusion. The Castillo controls trace the four stairways and temple walls, excluding foliage and visibly saturated sky near terrace edges. Hidden stair cheeks and roof surfaces reuse local stone appearance.

## Reproduce

Run from the repository root with NumPy, SciPy, OpenCV, Pillow, splat-transform 3.12 and a Metal- or Vulkan-capable Spirula Studio installation. Set the tool paths for your installation. The default private working directory is shown below. It can be overridden using `STREET_PYRAMIDS_WORKSPACE`.

```sh
src=experiments/reconstruction/street_pyramids
data=/tmp/street-pyramids
export STREET_PYRAMIDS_WORKSPACE="$data"
for scene in giza castillo; do
    python3 pipeline/reconstruction/streetview.py "$src/$scene-select.json" "$data/$scene-photos" --radius 4 --capture --zoom 3 --max-panoramas 10 --max-tiles 480
    python3 pipeline/reconstruction/streetview.py "$src/$scene-select2.json" "$data/$scene-extra-photos" --radius 5 --capture --zoom 3 --max-panoramas 6 --max-tiles 240
done
python3 "$src/prep.py"
python3 "$src/build.py" castillo giza
python3 "$src/evaluate.py"
for scene in giza castillo; do
    dir="$data/$scene-output"
    splat-transform -w --gpu cpu --sog-version 2 "$dir/model.ply" "$dir/model.sog"
    splat-transform -w "$dir/model.sog" "$dir/decoded.ply"
    spirula train 3dgs --data "$dir/orbit" --init-ply "$dir/decoded.ply" --num-iterations 0 --cap-max 3000000 --scene-center none --eval-mode filename --eval-align 0 --eval-lpips 0 --save-eval-images 1 --disable-viewer 1 --output-dir-prefix "$dir" --output-dir-name renders
done
python3 "$src/score.py"
```

The final comparison uses a distinct camera center for each landmark. Its image is excluded from texture construction. The silhouette polygons are manually traced and the camera pose is fit with landmark controls on that image. The supplied results distinguish localization residuals from the interior color error. The held-out median-color comparator uses the actual reference image and is an oracle baseline. Spirula renders use blank target images to request camera views, so the scores printed by Spirula itself do not measure photo fidelity.

## Full-resolution Great Pyramid courses

Capture each of the three `giza-course-*-stations.json` lists into the corresponding `full`, `extra`, or `west` folder inside a private output directory. Use `pipeline/reconstruction/streetview.py` with a 4 m radius, zoom 5 and capture limits of 6 panoramas and 2100 tiles for the largest list. Run `python giza_courses.py OUTPUT giza-course-cameras.json` from this directory. Pack `OUTPUT/model.ply` using splat-transform v3.12.0 with CPU SOG v2.

The 203 risers and treads use Petrie's surveyed northeast corner elevations. Heights, source footprints, the held-out camera and packed-model comparison are recorded in the adjacent course JSON files. The rectangular shape of individual stones is visible in registered color where source resolution supports it. Individual block depths were not recovered.
