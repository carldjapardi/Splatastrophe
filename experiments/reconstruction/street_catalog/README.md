# Catalog survey and landmark exports, November 29, 2026

The initial sweep used 25 requested positions per subject. The CSV gives the center, ring radii in metres and approximate height for framing. The coverage JSON counts distinct returned camera centers, Google-attributed centers and downloaded, target-oriented views. A nearby camera can be inside another building or looking through trees. Follow-up positions and the specific training and validation cameras appear in the individual scene records. Reports and live models are linked in the project implementation plan.

## Reproducing the street imagery

Run `python -m experiments.reconstruction.street_catalog.survey SUBJECT EXTERNAL_DIRECTORY --capture` from the repository root. The capture uses the existing credential loader and writes original panoramas outside Git. Camera metadata, image hashes and project-specific image masks are retained for the published models. Google can replace imagery at the same coordinates, so exact reproduction uses the recorded captures. Fitting and validation views are taken from distinct camera positions wherever a held-out check is reported. Model fitting ran on local CPU, and the orbit checks used Metal or the browser. The Google API invoice was unavailable.

## The New York landmarks

The laser surveys come from [USGS 3DEP, NY_NewYorkCity](https://s3-us-west-2.amazonaws.com/usgs-lidar-public/NY_NewYorkCity/ept.json). Their horizontal coordinates are Web Mercator scaled to local metres at each landmark latitude. The Z coordinate is the source elevation. Run `python -m experiments.reconstruction.street_catalog.new_york_survey CAPTURE_ROOT` with NumPy, laspy and lazrs installed. The two laser.npy files are external working data.

The Statue of Liberty uses Mesheritage’s Liberty Island video scan. The scan includes both the figure and Fort Wood. A yaw, uniform scale and translation align it to USGS returns. The recorded fitting error is one-way, capped at four metres and calculated on the registration samples. Three Google cameras supply color. Photograph 07 is reserved for checking visible samples. Outside photographic coverage, the transfer uses nearby colors, scan luminance or the fort’s archived colors. `liberty.py DIRECTORY` takes the reference GLB, laser returns and calibrated views. The script works with metre coordinates prior to a final render scale of 20 metres per viewer unit.

For the Brooklyn Bridge, `brooklyn.py CAPTURE_ROOT OUTPUT.ply` crops the measured deck, towers and cables from the USGS returns. Two registered views contribute surface colors, and a third river view checks the transfer. The export uses 100 metres per viewer unit. The retained region covers the suspended spans and part of the approaches. The artist-facing preview preserves gaps where the airborne survey sparsely sampled slender cables. Each New York result JSON reports the number of directly photo-colored samples.

## Archive surfaces

The individual archive records identify the author, source record, license and original file checksum. `sample_archive.py INPUT.glb OUTPUT.ply` uses the glTF node transforms, samples triangles by area and reads the original texture at the sampled UV coordinates. Exports normalize the largest dimension to three viewer units. Use 700,000 samples for Venus de Milo and Tukuturi, and 1,150,000 for Huanghuacheng and the Acropolis. Tukuturi uses `--untextured` and DracoPy for the original compressed mesh. Its shape is rendered with neutral shading. The other three retain their source photographic texture. These four exports use external survey sources. The Google cameras evaluated in the first pass did not provide usable close-ups of their subjects.

Pack the PLY exports with `splat-transform --gpu cpu --sog-version 2 INPUT.ply OUTPUT.sog` (version 3.12.0). The playground catalog includes the first 12 hexadecimal characters of the packed asset’s SHA-256 digest in its filename. Stored photographs and credentials are excluded from these records.

The Athena Nike Temple visible from the western overlook belongs to the entrance complex. The [three-camera Athens audit](../street_athens/heldout.json) records why those images did not supply Parthenon colors. For the Torreón at Machu Picchu, [the CAST survey and the independent Street View check](../street_machu/sources.json) cover the temple and its rock foundation.
