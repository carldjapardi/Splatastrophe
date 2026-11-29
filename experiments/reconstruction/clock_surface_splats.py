"""Texture the published Clock Tower mesh using training photos and export thin splats."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def camera_project(points, f):
    n2w = np.asarray(f["transform_matrix"], dtype=np.float32)
    r = n2w[:3, :3] @ np.diag([1., -1., -1.]).astype(np.float32)
    view = (points - n2w[:3, 3]) @ r
    depth = view[:, 2]
    uv = view[:, :2] / np.maximum(depth[:, None], .001)
    r2 = (uv * uv).sum(axis=1)
    radial = 1 + f.get("k1", 0) * r2 + f.get("k2", 0) * r2**2 + f.get("k3", 0) * r2**3
    x = uv[:, 0] * radial * f["fl_x"] + f["cx"]
    y = uv[:, 1] * radial * f["fl_y"] + f["cy"]
    return x, y, depth, n2w[:3, 3]


def bilinear(img, x, y):
    xi = x.astype(np.int64)
    yi = y.astype(np.int64)
    fx = (x - xi)[:, None]
    fy = (y - yi)[:, None]
    return ((1-fx)*(1-fy)*img[yi, xi] + fx*(1-fy)*img[yi, xi+1]
            + (1-fx)*fy*img[yi+1, xi] + fx*fy*img[yi+1, xi+1])


def mesh_points(mesh_path, scene, count):
    mesh = PlyData.read(str(mesh_path))
    vert = mesh["vertex"].data
    xyz = np.column_stack([vert[k] for k in "xyz"])
    xyz = xyz.astype(np.float32)
    normals = np.column_stack([vert[k] for k in ("nx", "ny", "nz")]).astype(np.float32)
    faces = np.stack(mesh["face"].data["vertex_indices"])
    origin = np.asarray(scene["origin"])
    h = scene["height"]
    b = np.array([scene[k] for k in ("front", "side", "up")])
    pos = (xyz-origin) @ b.T / h
    radius = np.linalg.norm(pos[:, :2], axis=1)
    fitted = np.where(pos[:, 2] > .82, .102, np.where(pos[:, 2] < .1, .118, .135))
    keep = (radius < fitted) & (pos[:, 2] > -.022) & (pos[:, 2] < 1.027)
    faces = faces[np.all(keep[faces], axis=1)]
    edge_a, edge_b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(edge_a), dtype=np.int8), (edge_a, edge_b)), shape=(len(xyz), len(xyz)))
    _, components = connected_components(graph, directed=False)
    face_components = components[faces[:, 0]]
    _, frequency = np.unique(face_components, return_counts=True)
    weights = np.bincount(face_components)
    faces = faces[weights[face_components] >= max(frequency)*.006]
    tri = xyz[faces]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) * .5
    rng = np.random.default_rng(45)
    chosen = rng.choice(len(faces), count, p=area/area.sum())
    chosen_faces = faces[chosen]
    u, v = rng.random((2, count), dtype=np.float32)
    s = np.sqrt(u)
    bary = np.stack([1-s, s*(1-v), s*v], axis=1)
    points = (xyz[chosen_faces] * bary[:, :, None]).sum(axis=1)
    dirs = unit((normals[chosen_faces] * bary[:, :, None]).sum(axis=1))
    axis = np.asarray(scene["up"],dtype=np.float32)
    vec = points - origin
    radial = vec - (vec @ axis)[:, None]*axis
    exterior = (points-origin)@axis>.07*h
    if np.median((dirs[exterior]*unit(radial[exterior])).sum(axis=1)) < 0:
        dirs = -dirs
    return points, dirs, np.sqrt(area.sum()/count)


def colors(points, normals, source, scene):
    meta = json.loads((source/"capture/transforms.json").read_text())
    split = json.loads((source/"coverage.json").read_text())
    names = {Path(s["output"]).stem: s["name"] for s in split["selected"]}
    strongest = np.zeros(len(points), dtype=np.float32)
    assigned = np.zeros((len(points), 3), dtype=np.float32)
    weighted_colors = np.zeros_like(assigned)
    weight_sum = np.zeros(len(points), dtype=np.float32)
    views = np.zeros(len(points), dtype=np.uint8)
    for f in meta["frames"]:
        label = Path(f["file_path"]).stem
        if not label.startswith("train_"):
            continue
        with Image.open(source/"originals"/names[label]) as photo:
            rgb = np.asarray(photo.convert("RGB"))
        height, width = rgb.shape[:2]
        projection = dict(f)
        for amount, keys in ((width/f["w"],("fl_x", "cx")), (height/f["h"],("fl_y", "cy"))):
            for key in keys:
                projection[key] = f[key]*amount
        x, y, z, camera = camera_project(points, projection)
        valid = (z > .01) & (x > 1) & (x < width-2) & (y > 1) & (y < height-2)
        idx = np.flatnonzero(valid)
        if len(idx) < 800:
            continue
        ratio = max(width, height)/960.
        depth_map = np.zeros((int(np.ceil(height/ratio)), int(np.ceil(width/ratio))), dtype=np.float32)
        smallx = (x[idx]/ratio).astype(np.int32)
        smally = (y[idx]/ratio).astype(np.int32)
        np.maximum.at(depth_map, (smally, smallx), 1/z[idx])
        depth_map = cv2.dilate(depth_map, np.ones((3,3), np.uint8))
        nearest = 1/np.maximum(depth_map[smally, smallx], .001)
        facing = (normals[idx] * unit(camera-points[idx])).sum(1)
        real_mask = np.asarray(Image.open(source/"masked/images"/(label+".png")).getchannel("A"))
        mask_w = np.clip((x[idx]*real_mask.shape[1]/width).astype(np.int32),0,real_mask.shape[1]-1)
        mask_h = np.clip((y[idx]*real_mask.shape[0]/height).astype(np.int32),0,real_mask.shape[0]-1)
        take = (z[idx] < nearest + .009*scene["height"]) & (facing > .10) & (real_mask[mask_h,mask_w] > 127)
        p = idx[take]
        if not len(p):
            continue
        sampled = bilinear(rgb, x[p], y[p]).astype(np.float32) / 255.
        factor = (facing[take]**4) * (scene["height"] / z[p])**2
        better = factor > strongest[p]
        assigned[p[better]] = sampled[better]
        strongest[p[better]] = factor[better]
        weighted_colors[p] += sampled * factor[:,None]
        weight_sum[p] += factor
        views[p] += 1
    experienced = weight_sum > 0
    print(f"Photo visibility {experienced.sum():,} / {len(points):,} surface samples; median {np.median(views)} photos")
    if experienced.mean() < .78:
        raise ValueError("Too much of the surface has no recorded color")
    result = assigned.copy()
    result[experienced] = .68*assigned[experienced]+.32*weighted_colors[experienced]/weight_sum[experienced,None]
    fallback = cKDTree(points[experienced]).query(points[~experienced], workers=4)[1]
    result[~experienced] = result[experienced][fallback]
    return result, experienced


def splat(points, normals, color, spacing, height, output):
    reference = np.broadcast_to(np.array([0.,0.,1.]), normals.shape).copy()
    reference[np.abs(normals[:, 2]) > .88] = (0.,1.,0.)
    tangent = unit(np.cross(reference,normals))
    bitangent = unit(np.cross(normals,tangent))
    q = Rotation.from_matrix(np.stack([tangent,bitangent,normals],axis=-1)).as_quat(scalar_first=True)
    keys = ["x","y","z","f_dc_0","f_dc_1","f_dc_2","opacity",
        "scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"]
    rows = np.empty(len(points), dtype=[(key,"f4") for key in keys])
    for i in range(3):
        rows[keys[i]] = points[:,i]
        rows[f"f_dc_{i}"] = (color[:,i]-.5)/.28209479177387814
        rows[f"scale_{i}"] = np.log(.70*spacing if i<2 else .00010*height)
    for i in range(4):
        rows[f"rot_{i}"] = q[:,i]
    rows["opacity"] = 3.4
    PlyData([PlyElement.describe(rows,"vertex")]).write(str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Heritage3DMtl v3 Clock Tower mesh.ply")
    parser.add_argument("--scene", type=Path, required=True, help="Directory with tower-view.json, coverage.json, capture/transforms.json, originals/, and masked/images/")
    parser.add_argument("--output", type=Path, required=True, help="Output Gaussian PLY")
    args = parser.parse_args()
    scene = json.loads((args.scene / "tower-view.json").read_text())
    points, normals, spacing = mesh_points(args.mesh, scene, 300_000)
    color, observed = colors(points, normals, args.scene, scene)
    splat(points, normals, color, spacing, scene["height"], args.output)
    stats = {
        "splats": len(points),
        "photo_supported_fraction": float(observed.mean()),
        "sample_spacing": float(spacing),
    }
    args.output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
