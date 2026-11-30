# Cutty Sark upper hull and rigging

This study records the exposed upper western hull, three masts, yards and a subset of the visible standing rigging. From the opposite promenade the glass and dockside exhibits obscure the underside and much of the deck. The gallery, the deep hull, hidden deck surfaces and interiors are absent. No external ship 3D model was used.

The input is six July 2022 project-authorized Google Street View panoramas, © Google. Four low-resolution source stations and two primary-detail stations overlap along the western promenade. Five stations numbered 0, 1, 2, 4, 5 contribute to fitting. Station 3 is reserved for testing. Matched public survey locations, camera metadata, source-byte hashes and output-byte hashes are supplied here. Look up the images through the authorized Street View pipeline. Cached exact p00.jpg through p05.jpg and high0.jpg live outside Git. high2.jpg was used in an alternate experiment only.

The original widely spaced test yielded zero COLMAP models, while the six-image western sequence registered 384 sparse tracks. Repeating with the evaluation camera removed produced a five-camera baseline with 154 tracks. Repeated rigging misled the automatic poses; the final camera solve instead uses official geographic locations, the known perspectives and 28 identifiable points outlining three masts and the hull. Three mast axes and 15 yard spars were traced from the real photography. Several secondary photos support yard angles; knots and unobserved portions of the spars are approximate. The upper hull uses five measured image silhouettes. Photographic samples from a 2,000-pixel crop of the southwest image supply 85,815 upper hull and deck samples and 69,023 rigging samples. A further 13,209 samples lie on measured masts and yardarm supports. Bounded depth interpolation of rig pixels and the bays between spars is approximate. The SOG has 168,047 splats.

The sixth photo resection yields 38 inliers. In photo blocks withheld from resection, 10 of 83 feature candidates project within 6 px and the median error of all candidates is 57.6 px at 1280 wide. RGB MAE is 58.4/255 on 31,390 covered withheld pixels. An independently hand-resected camera has two disjoint control-point residuals of 31.2 px and 74.2 px. This is a source-facing study with unresolved fore/aft depth and incomplete thin ropes. The complete underside cannot be verified using these pictures.

The University of the West of Scotland, Smartify and Royal Museums Greenwich documented an independent lidar-assisted model. Their publication describes tour artwork manually modeled using survey point clouds. An openly downloadable licensed survey of the full ship was not identified. https://www.uws.ac.uk/news/legendary-cutty-sark-recreated-in-vr

## Reproduce

The scripts refer to one work directory and to ../scripts/views.py, the shared rectilinear panorama sampler in the adjacent Rome/Petra scripts directory. Stage p00.jpg ... p05.jpg, high0.jpg and captures.json there. Use the main checkout on PYTHONPATH with SciPy, OpenCV, NumPy, trimesh, plyfile and Pillow. The archived cameras.json and xyz.npy supply the initial sparse baseline. They can also be regenerated with pycolmap 4.2.1 using fit_five.py and export.py after running west.py. The helper modules contain all the landmark coordinates, polygons and pose constraints.

    python gather.py
    python zoom.py
    python west.py
    python geo.py
    python ship.py
    python rig.py
    python surface.py
    python independent.py surface
    python surface_check.py
    splat-transform --gpu cpu --sog-version 2 surface.ply cutty-surface.sog

The temporary ship-world and clean-world files are intermediate geometry. The archived PLY validated before SOG quantization is surface.ply. Four zero-iteration Spirula views of the decoded SOG are available, with camera transforms in orbit.json. The matched held-out photograph appears next to the projected source colors in surface-independent.jpg.
