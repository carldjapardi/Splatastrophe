"""Test local tangent-width relief on confirmed small native scan gaps in a production SOG."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def read_sog(source, decoded):
    with zipfile.ZipFile(source) as archive:
        blobs = {name: archive.read(name) for name in archive.namelist()}
    meta = json.loads(blobs["meta.json"])
    if meta["version"] != 2 or meta["scales"]["files"] != ["scales.webp"]:
        raise ValueError("Expected v2 SOG with one packed scale texture")
    with decoded.open("rb") as file:
        head = [next(file).decode("ascii").strip() for _ in range(3)]
        count = int(head[-1].removeprefix("element vertex "))
        fields = []
        for line in file:
            label = line.decode("ascii").strip()
            if label == "end_header":
                break
            fields.append(label.removeprefix("property float "))
        rows = np.fromfile(file, dtype="<f4").reshape(count, len(fields))
    def pixels(name):
        return np.asarray(Image.open(BytesIO(blobs[name])).convert("RGBA"))
    lo = pixels("means_l.webp").reshape(-1, 4)[:count, :3].astype(np.uint16)
    hi = pixels("means_u.webp").reshape(-1, 4)[:count, :3].astype(np.uint16)
    low, high = np.array(meta["means"]["mins"]), np.array(meta["means"]["maxs"])
    vals = low + (high-low) * (lo | (hi << 8)) / 65535
    xyz = np.sign(vals) * np.expm1(np.abs(vals))
    scales = pixels("scales.webp").copy()
    quantized = scales.reshape(-1, 4)[:count, :3]
    codebook = np.asarray(meta["scales"]["codebook"])
    assert count == meta["count"] and np.allclose(xyz, rows[:, [fields.index(n) for n in ("x", "y", "z")]], atol=4e-6)
    assert np.allclose(codebook[quantized], rows[:, [fields.index("scale_" + str(i)) for i in range(3)]])
    rotations = rows[:, [fields.index("rot_" + str(i)) for i in range(4)]]
    return blobs, xyz, scales, codebook, rotations


def camera_depth(poses, depth):
    cam = poses["preset"]
    yaw, pitch = cam["yaw"], cam["pitch"]
    outward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross([0, 0, 1], outward)
    right /= np.linalg.norm(right)
    up = np.cross(outward, right)
    eye = np.asarray(cam["target"]) + cam["distance"] * outward
    basis = np.column_stack((right, up, -outward))
    h, w = depth.shape
    focal = .5 * h / np.tan(np.radians(22.5))
    yy, xx = np.indices(depth.shape)
    rays = np.stack(((xx + .5 - w/2)/focal, (h/2 - yy - .5)/focal, np.ones_like(depth)), axis=2)
    world = np.zeros_like(rays)
    finite = np.isfinite(depth)
    world[finite] = eye + (rays[finite] * depth[finite, None]) @ basis.T
    return world, eye, basis, focal


def select(run_dir, mask_dir, xyz, tree, normals, logs):
    white = np.asarray(Image.open(run_dir / "front-size0-fill0-white.png").convert("RGB"), dtype="f")
    black = np.asarray(Image.open(run_dir / "front-size0-fill0-black.png").convert("RGB"), dtype="f")
    alpha = 1 - (white-black).mean(axis=2)/255
    poses = json.loads((run_dir / "render.json").read_text())
    depth = np.load(mask_dir / "front-depth.npy")
    world, eye, basis, focal = camera_depth(poses, depth)
    interior = binary_erosion(np.isfinite(depth), iterations=6)
    mesh_normal = np.cross(world[1:-1, 2:] - world[1:-1, :-2], world[2:, 1:-1] - world[:-2, 1:-1])
    mesh_normal /= np.maximum(1e-8, np.linalg.norm(mesh_normal, axis=2, keepdims=True))
    plane = np.pad(mesh_normal, ((1, 1), (1, 1), (0, 0)))[interior & (alpha < .9)]
    positions = world[interior & (alpha < .9)]
    h, w = depth.shape
    distance, ids = tree.query(positions, k=12, distance_upper_bound=.075)
    safe = np.minimum(ids, len(xyz)-1)
    dot = (normals[safe] * plane[:, None]).sum(axis=2)
    offset = ((xyz[safe] - positions[:, None]) * plane[:, None]).sum(axis=2)
    thin = logs[safe, 2] < logs[safe, :2].min(axis=2) + np.log(.5)
    cam = (xyz[safe] - eye) @ basis
    u = np.clip(np.floor(w/2 + focal * cam[:,:,0] / cam[:,:,2]).astype(int), 0, w-1)
    v = np.clip(np.floor(h/2 - focal * cam[:,:,1] / cam[:,:,2]).astype(int), 0, h-1)
    accept = np.isfinite(distance) & (np.abs(dot) > .85) & (np.abs(offset) < .020) & thin & interior[v,u]
    return np.unique(ids[accept]), int(len(positions))


def run(source, decoded, diagnostics, masks, output):
    blobs, xyz, scales, codebook, rotations = read_sog(source, decoded)
    original = scales.copy()
    flat = scales.reshape(-1, 4)
    tree = cKDTree(xyz)
    normals = Rotation.from_quat(rotations, scalar_first=True).apply([0,0,1])
    logs = codebook[flat[:len(xyz), :3]]
    ids = []
    results = {}
    for name in ("fountain-seam", "basin-rim"):
        label = f"current-detail-{name}"
        chosen, gaps = select(diagnostics / label, masks / label, xyz, tree, normals, logs)
        ids.append(chosen)
        results[name] = {"measured_gap_pixels_after_6_px_erosion": gaps, "splats_selected": len(chosen)}
    selected = np.unique(np.concatenate(ids))
    targets = logs[selected, :2] + np.log(1.12)
    flat[selected, :2] = np.argmin(np.abs(targets[:, :, None] - codebook), axis=2)
    changed = np.flatnonzero((flat[:, :2] != original.reshape(-1, 4)[:, :2]).any(axis=1))
    assert (flat[:, 2:] == original.reshape(-1, 4)[:, 2:]).all() and np.isin(changed, selected).all()
    if not len(changed):
        raise ValueError("No appropriate mesh-supported low coverage points to patch")
    webp = BytesIO()
    Image.fromarray(scales).save(webp, format="WEBP", lossless=True, method=5, exact=True)
    assert np.array_equal(scales, np.asarray(Image.open(webp).convert("RGBA")))
    blobs["scales.webp"] = webp.getvalue()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in blobs.items():
            archive.writestr(name, data)
    with zipfile.ZipFile(source) as before, zipfile.ZipFile(output) as after:
        assert {name for name in before.namelist() if before.read(name) != after.read(name)} == {"scales.webp"}
    ratios = np.exp(codebook[flat[changed, :2]] - logs[changed, :2])
    results.update({"total_splats": len(xyz), "changed_splats": len(changed), "actual_width_ratio_range": [float(ratios.min()), float(ratios.max())]})
    output.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "decoded", "diagnostics", "masks", "output"):
        parser.add_argument(field, type=Path)
    run(**vars(parser.parse_args()))
