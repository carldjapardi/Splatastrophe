from pathlib import Path
import pycolmap as p, json, numpy as np

r = p.Reconstruction("petra-sfm/0")
out = {}
xyz = []
rgb = []
for img in r.images.values():
    m = img.cam_from_world().matrix()
    pts = [i for i in img.points2D if i.has_point3D()]
    out[img.name] = dict(
        R=m[:, :3].tolist(),
        t=m[:, 3].tolist(),
        K=r.cameras[img.camera_id].calibration_matrix().tolist(),
        uv=[pt.xy.tolist() for pt in pts],
        world=[r.points3D[pt.point3D_id].xyz.tolist() for pt in pts],
    )
for pt in r.points3D.values():
    xyz.append(pt.xyz)
    rgb.append(pt.color)
Path("petra-cameras.json").write_text(json.dumps(out))
np.savez("petra-sparse.npz", xyz=xyz, rgb=rgb)
