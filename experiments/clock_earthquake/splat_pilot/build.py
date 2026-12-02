"""Build the local Clock Tower cutaway and masonry sample from the catalog SOG."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/reconstruction/street_towers"))
from sog import decode

LEVELS = (4.05, 6.70, 9.40, 12.10)
BLOCK = (0.74, 0.24, 0.32)  # assumed width, depth and height in metres
SH0 = 0.28209479177387814
PLY_FIELDS = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")


def world_transform(alignment):
    yaw = alignment["yawRadians"]
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    origin = np.array(alignment["originInMeters"])
    height = alignment["heightMeters"]
    return rotation, origin, height


def box_surface(center, size, step, exclude=None):
    """Sample the exposed faces of a solid rectangular member."""
    lo = np.asarray(center) - np.asarray(size) / 2
    hi = np.asarray(center) + np.asarray(size) / 2
    sides = []
    for axis in range(3):
        u, v = [i for i in range(3) if i != axis]
        axes = []
        for i in (u, v):
            n = max(1, int(np.ceil(size[i] / step)))
            axes.append(lo[i] + (np.arange(n) + .5) * size[i] / n)
        uv = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
        for sign, plane in ((-1, lo[axis]), (1, hi[axis])):
            if (axis, sign) == exclude:
                continue
            points = np.empty((len(uv), 3))
            points[:, [u, v]], points[:, axis] = uv, plane
            sides.append(points)
    return np.concatenate(sides)


def write_ply(path, points, colors, sigma):
    colors = np.broadcast_to(colors, points.shape)
    rows = np.zeros((len(points), len(PLY_FIELDS)), dtype="<f4")
    rows[:, :3] = points
    rows[:, 6:9] = (colors - .5) / SH0
    rows[:, 9] = 2.2
    rows[:, 10:13] = np.log(sigma)
    rows[:, 13] = 1
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n"
    header += "".join(f"property float {name}\n" for name in PLY_FIELDS) + "end_header\n"
    with path.open("wb") as output:
        output.write(header.encode("ascii"))
        rows.tofile(output)


def shade_faces(points, center, size, color):
    """Give adjacent faces different tones so the thickness reads when a part turns."""
    local = (points - center) / (np.asarray(size) / 2)
    normal_axis = np.abs(local).argmax(axis=1)
    signed_axis = (local[np.arange(len(points)), normal_axis] > 0).astype(int)
    light = np.array(((.88, .75), (.81, .94), (.68, 1.04)))[normal_axis, signed_axis]
    grain = .984 + .016 * np.sin(points @ np.array((83., 113., 173.)))
    return np.clip((light * grain)[:, None] * color, 0, 1)


def lower_shaft():
    """Fit a simplified, open stairwell using the earlier replay's three lower levels."""
    concrete = np.array((.55, .53, .48))
    steel = np.array((.27, .30, .31))
    boxes = []
    for x in (-2.09, 2.09):
        for y in (-2.09, 2.09):
            boxes.append(((x, y, (LEVELS[0] + LEVELS[-1]) / 2), (.62, .62, LEVELS[-1] - LEVELS[0]), concrete))
    for z in LEVELS:
        for y in (-1.91, 1.91):
            boxes.append(((0, y, z), (4.20, 1.04, .21), concrete))
        for x in (-1.92, 1.92):
            boxes.append(((x, 0, z), (.52, 2.78, .21), concrete))
        boxes.append(((0, -1.24, z), (2.02, .34, .16), steel))
    for lower, upper in zip(LEVELS, LEVELS[1:]):
        mid = (lower + upper) / 2
        boxes.append(((0, 1.30, mid), (2.02, .71, .16), steel))
        for x, direction, start in ((-.54, 1, lower), (.54, -1, mid)):
            count = 8
            for index in range(count):
                u = (index + .5) / count
                y = -.95 + 2.14 * (u if direction == 1 else 1 - u)
                z = start + (index + 1) * (upper - lower) / (2 * count)
                boxes.append(((x, y, z), (.90, .29, .12), steel))
    points, colors = [], []
    for center, size, rgb in boxes:
        faces = box_surface(center, size, step=.052)
        points.append(faces)
        colors.append(shade_faces(faces, center, size, rgb))
    return np.concatenate(points), np.concatenate(colors)


def masonry_sample(local_points, rgb, alpha):
    center = np.array((.34, -3.24, 6.20))
    x, y, z = (local_points - center).T
    width, depth, height = BLOCK
    keep = (abs(x) < width / 2 + .05) & (abs(z) < height / 2 + .05) & (abs(y) < .13) & (alpha > 150)
    samples = local_points[keep] - center
    if len(samples) < 24:
        raise ValueError("Image coverage is too sparse for the chosen masonry sample")
    front = box_surface((0, 0, 0), BLOCK, step=.012)
    front = front[front[:, 1] == -depth / 2]
    _, indices = cKDTree(samples[:, [0, 2]]).query(front[:, [0, 2]])
    other = box_surface((0, 0, 0), BLOCK, step=.012, exclude=(1, -1))
    colors = rgb[keep][indices]
    exposed = np.clip(np.median(colors, axis=0) * .77, .14, .81)
    return np.vstack((front, other)), np.vstack((colors, shade_faces(other, 0, BLOCK, exposed))), len(samples)


def build(output):
    public = ROOT / "web/public"
    catalog = json.loads((public / "catalog.json").read_text())
    entry = next(item for item in catalog["buildings"] if item["id"] == "montreal-clock-tower")
    source = public / entry["asset"]
    alignment = json.loads((public / entry["structuralReplay"]).read_text())["alignment"]
    rotation, origin, height = world_transform(alignment)
    archive, world, colors, _, rgb, _ = decode(source)
    local = world * height
    local[:, :2] = local[:, :2] @ rotation - origin
    x, y, z = local.T
    # Remove only the near wall on two sides and leave the intact SOG available for comparison.
    opening = (z >= LEVELS[0] - .15) & (z <= LEVELS[-1] + .15) & ((x > 1.85) | (y < -1.85))
    atlas = colors.copy()
    pixels = atlas.reshape(-1, 4)[:len(world)]
    pixels[opening, 3] = 0
    encoded = BytesIO()
    Image.fromarray(atlas).save(encoded, "WEBP", lossless=True, exact=True)
    output.mkdir(parents=True, exist_ok=True)
    copyfile(source, output / "exterior.sog")
    with archive, ZipFile(output / "cutaway.sog", "w") as cutaway:
        for item in archive.infolist():
            cutaway.writestr(item, encoded.getvalue() if item.filename == "sh0.webp" else archive.read(item))
    interior, material = lower_shaft()
    interior[:, :2] = (interior[:, :2] + origin) @ rotation.T
    write_ply(output / "interior.ply", interior / height, material, .029 / height)
    block, block_rgb, samples = masonry_sample(local, rgb, colors.reshape(-1, 4)[:len(world), 3])
    write_ply(output / "block.ply", block, block_rgb, .008)
    target = (origin @ rotation.T / height).tolist()
    evidence = {
        "source_asset": entry["asset"],
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "exterior_splats": len(world),
        "hidden_for_cutaway": int(opening.sum()),
        "interior_splats": len(interior),
        "block_splats": len(block),
        "block_source_samples": samples,
        "block_m": BLOCK,
        "levels_m": LEVELS,
        "camera_target": [*target, float(np.mean(LEVELS) / height)],
        "camera_yaw": alignment["yawRadians"] - np.pi / 4,
    }
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    for file in ("index.html", "style.css", "viewer.js"):
        copyfile(Path(__file__).with_name(file), output / file)
    vendor = output / "vendor"
    vendor.mkdir(exist_ok=True)
    modules = ROOT / "web/node_modules"
    copyfile(modules / "playcanvas/build/playcanvas.mjs", vendor / "playcanvas.mjs")
    copyfile(modules / "@dimforge/rapier3d-compat/dist/rapier.mjs", vendor / "rapier.mjs")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
