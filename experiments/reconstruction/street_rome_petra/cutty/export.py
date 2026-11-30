import pycolmap as p, numpy as np, json

r = p.Reconstruction("five-sparse/0")
d = {}
for im in r.images.values():
    m = im.cam_from_world().matrix()
    d[im.name[0]] = dict(
        R=m[:, :3].tolist(),
        t=m[:, 3].tolist(),
        C=im.projection_center().tolist(),
        f=r.camera(im.camera_id).focal_length_x,
    )
json.dump(d, open("cameras.json", "w"))
np.save("xyz", np.array([pt.xyz for pt in r.points3D.values()]))
