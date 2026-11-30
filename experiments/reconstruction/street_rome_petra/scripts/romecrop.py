import numpy as np, cv2, trimesh
from raster import read

v, _ = read("rome-all.ply")
idx = np.load("rome-top-idx.npy")
# Points on the surveyed exterior footings, clicked in the high-resolution crop of the top view.
uv = np.array(
    [
        (110, 309),
        (141, 215),
        (227, 135),
        (345, 105),
        (463, 116),
        (563, 163),
        (631, 229),
        (648, 316),
        (624, 396),
        (554, 459),
        (447, 496),
        (316, 495),
        (210, 457),
        (135, 400),
    ],
    float,
)
xy = []
for px, py in uv:
    x = int(px / 2 + 275)
    y = int(py / 2 + 121)
    local = idx[y - 2 : y + 3, x - 2 : x + 3]
    xy.append(np.median(v[local[local >= 0], :2], axis=0))
((cx, cy), (a, b), angle) = cv2.fitEllipse(np.array(xy, "f"))
print(cx, cy, a, b, angle)
scene = trimesh.load_scene("rome-hf.glb", process=False)
lo = np.array([-16.819452, -6.89110, -1.5739908])
hi = np.array([19.389278, 7.513009, 2.2569497])
origin = (lo + hi) / 2
origin[2] = lo[2]
extent = max(hi - lo)
output = trimesh.Scene()
th = np.deg2rad(angle)
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
for node in sorted(scene.graph.nodes_geometry):
    trans, key = scene.graph[node]
    mesh = scene.geometry[key]
    vv = trimesh.transform_points(mesh.vertices, trans)[:, [0, 2, 1]].copy()
    vv[:, 1] *= -1
    vv = (vv - origin) / extent
    uvlocal = (vv[:, :2] - [cx, cy]) @ R / [a / 2, b / 2]
    rad = (uvlocal**2).sum(1)
    keep = np.all((rad < 1.020**2)[mesh.faces], axis=1)
    if not np.any(keep):
        continue
    sub = mesh.submesh([np.flatnonzero(keep)], append=True, repair=False)
    sub.apply_transform(trans)
    output.add_geometry(sub)
output.export("rome-cut.glb")
