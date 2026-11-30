# Cutty Sark measured lower body

The January 1922 Union Docks drydock survey, published by Basil Lubbock in 1924, supplies both measured sides and the keel bottom. The Library of Congress public-domain foldout is image 62 of item 24042398. The digitized longitudinal waterline offsets, section scale and sheer come from that image. The sheet also has a separate transverse drawing. Five checks at 2.5, 5, 10, 15 and 20 ft differ by 0.02–0.20 m in half-breadth. The January survey records a historic hull. The calibrated native frame follows the three standing masts in the site's July 2022 photographs.

Stage the source JPEGs identified in sources.json in a single directory using their Commons numeric page IDs as filenames. The reference input thumbnails are 1280 px on their long dimension. Supply NumPy, SciPy, OpenCV, Pillow and plyfile.

    python build.py /path/to/photos /path/to/output

The output is the outer hull surface plus keel underside in the original Cutty Sark native coordinate frame. deck.npz contains measured port and starboard sheer curves. hull-grid.npy is vertical × longitudinal × (native x, half breadth, native z). Reflect half breadth about native y = .009 to obtain either side. Deck detail and spars are supplied by the separate exterior reconstruction.

Three gallery perspectives register to Roman draft markings and the bow silhouette. Their masked samples directly color 42,373 of 333,013 splats. Unseen sides receive broad measured black-strake and Muntz-metal appearance values. Keel-photo sampling is longitudinally unlocalized. The four direct/material sources, author names, licenses and exact input hashes appear in sources.json. A separate Simon Armstrong gallery photo is reserved for verification. Seven withheld draft marks showed a median 1.24 px error at a 317 × 600 reference size. RGB error was 62.36/255 on 26,852 covered check pixels. Lighting changes under the roof are substantial.
