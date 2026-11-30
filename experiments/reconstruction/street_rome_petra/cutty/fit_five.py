from pathlib import Path
import pycolmap as p, numpy as np, sqlite3
from PIL import Image

root = Path("images")
out = Path("five-sparse")
out.mkdir(exist_ok=True)
db = out / "colmap.db"
ex = p.FeatureExtractionOptions()
ex.num_threads = 4
ex.sift.max_num_features = 12000
for i in [0, 1, 2, 4, 5]:
    name = f"{i}.jpg"
    w, h = Image.open(root / name).size
    f = 640 / np.tan(np.deg2rad(43.5))
    rd = p.ImageReaderOptions()
    rd.camera_model = "PINHOLE"
    rd.camera_params = f"{f},{f},{w / 2},{h / 2}"
    p.extract_features(
        db,
        root,
        image_names=[name],
        camera_mode=p.CameraMode.PER_IMAGE,
        reader_options=rd,
        extraction_options=ex,
        device=p.Device.cpu,
    )
ma = p.FeatureMatchingOptions()
ma.num_threads = 4
p.match_exhaustive(db, matching_options=ma, device=p.Device.cpu)
o = p.IncrementalPipelineOptions()
o.min_model_size = 3
o.mapper.init_min_num_inliers = 20
o.mapper.abs_pose_min_num_inliers = 12
o.ba_refine_focal_length = False
o.ba_refine_extra_params = False
o.random_seed = 235
mods = p.incremental_mapping(db, root, out, options=o)
print("models", [(i, m.num_reg_images(), m.num_points3D()) for i, m in mods.items()])
con = sqlite3.connect(db)
print(
    "two-view geometry",
    con.execute(
        "select pair_id,rows from two_view_geometries order by rows desc"
    ).fetchall(),
)
