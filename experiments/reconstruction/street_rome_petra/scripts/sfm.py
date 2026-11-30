from pathlib import Path
import pycolmap as p, numpy as np

out = Path("petra-sfm")
out.mkdir(exist_ok=True)
db = out / "sfm.db"
ex = p.FeatureExtractionOptions()
ex.num_threads = 3
ex.sift.max_num_features = 7000
rd = p.ImageReaderOptions()
rd.camera_model = "PINHOLE"
f = 700 / np.tan(np.deg2rad(38))
rd.camera_params = f"{f},{f},700,640"
p.extract_features(
    db,
    "petra-photos",
    image_names=["0.jpg", "1.jpg", "2.jpg", "4.jpg"],
    camera_mode=p.CameraMode.SINGLE,
    reader_options=rd,
    extraction_options=ex,
    device=p.Device.cpu,
)
ma = p.FeatureMatchingOptions()
ma.num_threads = 3
p.match_exhaustive(db, matching_options=ma, device=p.Device.cpu)
o = p.IncrementalPipelineOptions()
o.min_model_size = 3
o.mapper.init_min_num_inliers = 35
o.ba_refine_focal_length = False
o.ba_refine_extra_params = False
o.random_seed = 235
models = p.incremental_mapping(db, "petra-photos", out, options=o)
for i, m in models.items():
    print("RESULT", i, m.num_reg_images(), m.num_points3D())
