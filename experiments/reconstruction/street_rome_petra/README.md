# Al-Khazneh and Colosseum photographic reconstruction

Each scene has four fixed zero-iteration renders of a decoded SOG. Use the eval-render PNGs in the corresponding *-final-views directory. Blank renderer reference frames are placeholders for camera dispatch. All photographic evaluation results come from real withheld images and appear in records/*validation* or records/colosseum-independent.json.

## Photography and geometry

Project-authorized Google Map Tiles Street View photographs, © Google. Each source or validation camera is recorded with position, date, orientation, dimensions and attribution in the three capture manifests. See records/sha256.json for exact local JPEG, source mesh, raw splat and SOG checksums. Identical input requires the archived capture bytes since live Street View changes over time. The strong color transfer on the Colosseum was rejected following the independent test, so those six stations assessed candidate selection. Their photographs supplied no output colors or 3D vertex positions.

Al-Khazneh: ThomasNicodeme Studio design 3D, “Petra Treasure ¦ Al-Khazneh Photogrammétrie test”, CC BY 4.0. https://zenodo.org/records/10241208 and https://sketchfab.com/3d-models/3bd9120ff8854d6292a55892a4565269 . Registered four source cameras and six stereo pairs. Station 3 is withheld. Bounded color/depth sampling uses the archival scan where stereo support is sparse. Remaining gaps include the top cornice, clipped sunlit rock and the unseen reverse of the carved rock facade. The scene uses normalized units.

Colosseum: Brian Trepanier, “Colosseum, Rome, Italy”, CC BY 4.0. https://zenodo.org/records/10386979 and https://sketchfab.com/3d-models/535dc96e586f40bd956ea3cbff810055 . The asset is a textured city mesh. Its publisher does not document the acquisition technique. We crop the amphitheatre to its measured footprint with its as-built uneven rim, adapt its color using three visible street elevations and leave archival colors under the calibrated white balance elsewhere. OpenStreetMap contributors, https://www.openstreetmap.org/relation/1834818 , ODbL 1.0. The six nearby camera tests vary substantially in geometric confidence, and the third source group includes one numerical regression. Unobserved inner passages and the finer arch voids depend on the archival mesh.

## Reproduction

Stage petra.glb, rome-hf.glb, colosseum.osm and the three directories petra-high, rome-high and rome-neighbors with their original pano_###.jpg and manifest.json files in the working directory. The source coordinates are in the manifests. Obtain photos via the project's pipeline.reconstruction.streetview module with the authorized key. The manifests record tile zoom and resolution. EPIPOLAR correspondence, scene masks, manually identified image-to-scan ties, thresholds and camera parameters are explicit in the scripts.

Copy scripts/*.py into the working directory. Set PYTHONPATH to the Splatastrophe checkout and its Python dependencies. The reference environment used NumPy, SciPy, OpenCV, Pillow, plyfile and trimesh, with pycolmap 4.2.1 in a separate interpreter. Run the following in order; use an empty petra-sfm directory for a new fit. The exact archived fits in records allow comparison when SfM chooses a different similarity coordinate frame.

    python -m experiments.reconstruction.surface_landmarks.landmark_mesh petra.glb petra-all.ply --count 900000
    python -m experiments.reconstruction.surface_landmarks.landmark_mesh rome-hf.glb rome-all.ply --count 950000
    python raster.py
    python views.py
    $PYCOLMAP_PYTHON sfm.py
    $PYCOLMAP_PYTHON exportmodel.py
    python stereo2.py
    python petrafinal.py
    python petrajoin_extended.py
    python petra_resample.py
    python petraqa_photo.py
    python romecrop.py
    python -m experiments.reconstruction.surface_landmarks.landmark_mesh rome-cut.glb rome-base.ply --count 1600000
    python romealign.py
    python neighbor_views.py
    python rome_neighbors_qa.py
    splat-transform --gpu cpu --sog-version 2 petra-photographic.ply petra-final.sog
    splat-transform --gpu cpu --sog-version 2 colosseum-final.ply colosseum-final.sog

Source capture and reconstruction ran locally on CPU. Zero-iteration Spirula renders ran on Apple Metal. Google Maps API billing totals were unavailable. See records for exact orbit transforms and output checksums.

The separate [Cutty Sark reconstruction](cutty/README.md) contains the ship cameras, source coverage, reconstruction and independent checks.
