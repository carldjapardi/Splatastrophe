"""Stage CPU-built structural splats into an existing playground build for comparison."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from build import ROOT, SH0, SOURCE_EXTERIORS, box_surface, decode, lower_shaft, shade_faces, westmount_interior, world_transform

MATERIALS = {
    "facing": dict(density=1850, ductile=False, tensile=25_000, cohesion=64_000, friction=.65, compressive=20_000_000),
    "facing-connection": dict(density=1850, ductile=False, tensile=14_000, cohesion=115_000, friction=.4, compressive=20_000_000),
    "hall-connection": dict(density=1850, ductile=False, tensile=30_000, cohesion=115_000, friction=.4, compressive=20_000_000),
    "frame": dict(density=2350, ductile=True, yield_=230_000_000, hinge_rotation=.14),
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def append_splats(archive, output, points, colors, sigma):
    """Append to a v2 atlas and keep every existing splat at its original row index."""
    meta = json.loads(archive.read("meta.json"))
    if meta["version"] != 2 or "shN" in meta:
        raise ValueError("Expected an RGB-only SOG v2")
    previous = meta["count"]
    meta["count"] += len(points)
    lo, hi = (np.asarray(meta["means"][key]) for key in ("mins", "maxs"))
    log_points = np.sign(points) * np.log1p(abs(points))
    if ((log_points < lo) | (log_points > hi)).any():
        raise ValueError("Generated splats exceed the source quantization bounds")
    encoded = np.rint(65535 * ((log_points - lo) / (hi - lo))).astype(np.uint16)

    def codebook(key, values):
        table = np.asarray(meta[key]["codebook"])
        position = np.clip(np.searchsorted(table, values), 1, len(table) - 1)
        return (position - (abs(values - table[position - 1]) <= abs(values - table[position]))).astype(np.uint8)

    def atlas_rows(rgb, alpha):
        return np.column_stack((np.broadcast_to(rgb, (len(points), 3)), np.full(len(points), alpha))).astype(np.uint8)

    add = {
        "means_l.webp": atlas_rows(encoded & 255, 255),
        "means_u.webp": atlas_rows(encoded >> 8, 255),
        "quats.webp": atlas_rows([128, 128, 128], 252),
        "scales.webp": atlas_rows(codebook("scales", np.log(sigma)), 255),
        "sh0.webp": atlas_rows(codebook("sh0", (colors - .5) / SH0), 239),
    }
    with ZipFile(output, "w") as destination:
        width = 4 * math.ceil(math.sqrt(meta["count"]) / 4)
        height = width
        for name, rows in add.items():
            with Image.open(BytesIO(archive.read(name))) as frame:
                image = np.zeros((height * width, 4), dtype=np.uint8)
                image[:previous] = np.asarray(frame.convert("RGBA")).reshape(-1, 4)[:previous]
            image[previous:meta["count"]] = rows
            encoded_image = BytesIO()
            Image.fromarray(image.reshape(height, width, 4)).save(encoded_image, "WEBP", lossless=True, exact=True)
            destination.writestr(ZipInfo(name), encoded_image.getvalue())
        destination.writestr(ZipInfo("meta.json"), json.dumps(meta))


def panels(points, active, bands, around, axes, subdivisions):
    """Select the photographed surfaces by storey and façade region."""
    claimed = ~active
    for band, (low, high) in enumerate(zip(bands, bands[1:])):
        for axis, sign in axes:
            tangent = 1 - axis
            face = active & (points[:, 2] >= low) & (points[:, 2] < high)
            face &= (around == 2 * axis + int(sign > 0)) & ~claimed
            if face.sum() < subdivisions * 48:
                continue
            edges = np.quantile(points[face, tangent], np.linspace(0, 1, subdivisions + 1))
            for column, (start, end) in enumerate(zip(edges, edges[1:])):
                mask = face & (points[:, tangent] >= start) & (points[:, tangent] <= end) & ~claimed
                if mask.sum() < 48:
                    continue
                claimed |= mask
                yield (band, axis, sign, column), np.flatnonzero(mask)
    if np.count_nonzero(~claimed) > .04 * np.count_nonzero(active):
        raise ValueError("Unmapped active facade points")


def construct(entry, points, rgb, replay):
    clock = entry["id"] == "montreal-clock-tower"
    if clock:
        rotation, origin, meters = world_transform(replay)
        bands = (.34, 4.05, 9.4, 14.8, 20.2, 25.6, 31.0, 36.0, 40.75, 45.32)
        interior, interior_rgb = lower_shaft()
        depth, step, sigma = .24, .13, .0016
    else:
        rotation, origin, meters = np.eye(2), np.zeros(2), 6.5  # illustrative, common model scale
        bands = (.09, .78, 1.24, 1.77, 2.86)
        interior, interior_rgb = westmount_interior()
        depth, step, sigma = .055, .029, .017

    local = points * (meters if clock else 1)
    local[:, :2] = local[:, :2] @ rotation - origin
    unit = meters if clock else 1.

    def scene(xyz):
        xyz = np.asarray(xyz).copy()
        xyz[..., :2] = (xyz[..., :2] + origin) @ rotation.T
        return xyz / unit

    x, y, z = local.T
    if clock:
        side = (abs(y) > abs(x)).astype(int)
        active = (z >= bands[0]) & (np.maximum(abs(x), abs(y)) < 5.1)
    else:
        side = (abs(y) / 3.4 > abs(x) / 1.35).astype(int)
        tree = (y > 2.6) & (x < -1.06) & (rgb[:, 1] > rgb[:, 0] + .06)
        active = (z >= bands[0]) & (y > -3.21) & ~tree
    around = 2 * side + (local[np.arange(len(local)), side] > 0)
    exterior_ids = np.zeros(len(points), dtype="<u2")
    parts, joints = [], []
    added, colors, owners = [], [], []

    def part(name, role, material, center, size, proxy=None):
        c = scene(center)
        d = np.asarray(proxy if proxy is not None else size, dtype=float) / unit
        density = MATERIALS[material]["density"]
        mass = max(1., np.prod(size) * (meters / unit) ** 3 * density)
        parts.append(dict(id=name, role=role, material=material, min=(c - d / 2).tolist(), max=(c + d / 2).tolist(),
                          mass_kg=mass, rationale="Illustrative member fitted to the photo-derived exterior."))
        return len(parts)

    def joint(a, b, kind, material, anchor, axis, dimensions, **props):
        area = float(np.prod(dimensions))
        joints.append(dict(id=f"{a}/{b}", bodyA=a, bodyB=b, kind=kind, material=material, axis=axis,
                           center=scene(anchor).tolist(), area=area, b=dimensions[0], d=dimensions[1], **props))

    def add(points, colors_, owner):
        added.append(scene(points))
        colors.append(np.broadcast_to(colors_, points.shape))
        owners.append(np.full(len(points), owner, dtype="<u2"))

    if not clock:
        foundation = interior[:, 2] < bands[0]
        add(interior[foundation], interior_rgb[foundation], 0)

    for index, (lo, hi) in enumerate(zip(bands, bands[1:])):
        name = f"frame-{index}"
        band = local[(z >= lo) & (z < hi) & active]
        center = np.array((0., 0., (lo + hi) / 2))
        if clock:
            half = float(np.clip(np.quantile(np.maximum(abs(band[:, 0]), abs(band[:, 1])), .65) - .65, .42, 2.22))
            span = np.array((2 * half, 2 * half, hi - lo))
        else:
            span = np.array((1.23, 4.35, hi - lo))
        owner = part(name, "core", "frame", center, [span[0] * .46, span[1] * .46, span[2]], span)
        below = f"frame-{index - 1}" if index else "__ground__"
        joint(name, below, "bed" if index else "ground", "frame", [0, 0, lo], 2,
              (span[0] * meters / unit, span[1] * meters / unit),
              steel_area=(.24 if clock else .31) * (1 - .055 * index), steel_depth=span[0] * meters / unit)

        selected = (interior[:, 2] >= lo) & (interior[:, 2] < hi)
        if selected.any():
            add(interior[selected], interior_rgb[selected], owner)
        elif clock and lo < 40.75:
            concrete = np.array((.48, .47, .44))
            width = min(.52, span[0] * .23)
            for px in (-1, 1):
                for py in (-1, 1):
                    pier = center + [px * (span[0] / 2 - width / 2), py * (span[1] / 2 - width / 2), 0]
                    size = [width, width, hi - lo]
                    fill = box_surface(pier, size, step)
                    add(fill, shade_faces(fill, pier, size, concrete), owner)

    axes = ((0, -1), (0, 1), (1, -1), (1, 1))
    for (index, axis, sign, column), rows in panels(local, active, bands, around, axes, 2 if clock else 3):
        usable = local[rows]
        a, b = np.percentile(usable, [6, 94], axis=0)
        center = (a + b) / 2
        width = max(b[1 - axis] - a[1 - axis], step * 3)
        h = max(b[2] - a[2], step * 3)
        face = np.median(usable[:, axis])
        center[axis] = face - sign * (depth / 2 + step * .24)
        size = [depth, width, h] if axis == 0 else [width, depth, h]
        part_id = f"facing-{index}-{axis}-{sign + 1}-{column}"
        # The display keeps the surface-aligned thickness. Colliders approximate each panel in scene axes.
        pad = float(max(depth, min(width * .4, depth * 2.1)))
        owner = part(part_id, "cladding", "facing", center, size, [pad, pad, h * .90]
                     if clock else [size[0] * .88, size[1] * .88, h * .90])
        exterior_ids[rows] = owner
        fill = box_surface(center, size, step, exclude=(axis, sign))
        tangent = [1 - axis, 2]
        distances, nearest = cKDTree(usable[:, tangent]).query(fill[:, tangent], k=5)
        # Recess generated faces behind the nearby scan instead of using one
        # planar depth across windows, rooflines, or tapered geometry.
        actual = np.median(usable[nearest, axis], axis=1)
        fill[:, axis] += actual - face
        fill = fill[distances[:, 0] < 2.1 * step]
        color = np.clip(np.median(rgb[rows], axis=0) * .73, .12, .75)
        add(fill, shade_faces(fill, center, size, color), owner)
        joint(part_id, f"frame-{index}", "tie", "facing-connection" if clock else "hall-connection", center, axis,
              (width * meters / unit, h * meters / unit * .10))

    layout = dict(schemaVersion=1, id=entry["id"], metersPerUnit=meters, materials=MATERIALS, parts=parts, joints=joints,
                  seismic=dict(period_s=.7 if clock else .38, elf_k=1.2 if clock else .85, spectral_g=.19 if clock else .11))
    return layout, np.concatenate(added), np.concatenate(colors), np.concatenate([exterior_ids, *owners]), sigma


def stage(destination):
    public = ROOT / "web/public"
    catalog = json.loads((destination / "catalog.json").read_text())
    sources = {entry["id"]: entry for entry in json.loads((public / "catalog.json").read_text())["buildings"]}
    assembly_description = "The earthquake model includes a modeled interior and thicker facing with assumed connection strengths."
    for entry in catalog["buildings"]:
        if entry["id"] not in SOURCE_EXTERIORS:
            continue
        source = public / SOURCE_EXTERIORS[entry["id"]]
        replay = json.loads((public / entry["structuralReplay"]).read_text())["alignment"] if "structuralReplay" in entry else None
        archive, points, _, _, rgb, _ = decode(source)
        with archive:
            layout, added, colors, indices, sigma = construct(entry, points, rgb, replay)
            target = destination / "models" / f'{entry["id"]}-structure-preview.sog'
            append_splats(archive, target, added, colors, sigma)
        digest = sha256(target.read_bytes()).hexdigest()[:12]
        packed = target.with_name(f"{target.stem}-{digest}.sog")
        target.replace(packed)
        entry["asset"] = str(packed.relative_to(destination))
        description = sources[entry["id"]]["description"]
        entry["description"] = description if description.endswith(assembly_description) else f"{description} {assembly_description}"
        stem = f'models/{packed.stem}'
        entry["physics"] = dict(kind="structural-parts", layout=f"{stem}.json", splatIds=f"{stem}.bin")
        layout["asset"] = entry["asset"]
        layout["interior"] = dict(count=len(added), spacing_m=float(sigma * layout["metersPerUnit"]))
        write_json(destination / entry["physics"]["layout"], layout)
        indices.tofile(destination / entry["physics"]["splatIds"])
        print(f'{entry["id"]}: {len(points):,} original + {len(added):,} generated splats, {len(layout["parts"])} parts')
    write_json(destination / "catalog.json", catalog)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="A fresh web build copied into a local preview folder")
    stage(parser.parse_args().build)
