"""Sample the 2025 Berlin aerial survey at the Reichstag or Brandenburg Gate from fixed georeferenced tiles."""

import argparse
import gzip
import io
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
import trimesh

from experiments.reconstruction.surface_landmarks.landmark_mesh import convert

DATA = "https://berlin-wab.virtualcitymap.de/datasource-data/baselayer/mesh_2025/"


def build(cache, output, gate_base=None):
    manifest = json.loads(
        Path(__file__)
        .with_name(
            "gate-aerial-tiles.json" if gate_base else "reichstag-aerial-tiles.json"
        )
        .read_text()
    )
    longitude, latitude = np.deg2rad(manifest["origin"])
    cosine, sine = np.cos(latitude), np.sin(latitude)
    c, s = np.cos(longitude), np.sin(longitude)
    radius = 6378137 / np.sqrt(1 - 0.00669437999014 * sine**2)
    origin = radius * np.array([cosine * c, cosine * s, (1 - 0.00669437999014) * sine])
    enu = np.array(
        [[-s, c, 0], [-sine * c, -sine * s, cosine], [cosine * c, cosine * s, sine]]
    )
    merged = trimesh.Scene()
    for row in manifest["tiles"]:
        path = cache / row["file"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(DATA + row["file"], timeout=40) as response:
                raw = response.read()
            path.write_bytes(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        raw = path.read_bytes()
        header = struct.unpack_from("<4s6I", raw)
        if header[:2] != (b"b3dm", 1) or header[2] != len(raw):
            raise ValueError(f"Invalid b3dm tile {path}")
        glb = io.BytesIO(raw[28 + sum(header[3:]) :])
        tile = trimesh.load_scene(glb, file_type="glb", process=False)
        T = np.array(row["transform"]).reshape(4, 4)
        for node in tile.graph.nodes_geometry:
            matrix, key = tile.graph[node]
            mesh = tile.geometry[key].copy()
            v = trimesh.transform_points(mesh.vertices, matrix)[:, [0, 2, 1]].copy()
            v[:, 1] *= -1
            p = (v @ T[:3, :3].T + (T[:3, 3] - origin)) @ enu.T
            if gate_base:
                # Rotate the east/north survey axes onto the colonnade.
                angle = np.deg2rad(7)
                p[:, :2] = p[:, :2] @ np.array(
                    [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
                )
                x, y, z = p[mesh.faces].mean(axis=1).T
                keep = (abs(x + 1.8) < 9.5) & (abs(y + 1.7) < 33) & (z > 32) & (z < 78)
            else:
                x, y, z = p[mesh.faces].mean(axis=1).T
                # Crop to the measured exterior plus the west portico and eastern steps.
                core = (x > -55.5) & (x < 41.5) & (y > -67.5) & (y < 70)
                portico = (x > -66) & (x < 44) & (abs(y - 1) < 20)
                keep = (core | portico) & (z > 34) & (z < 91.5)
            if not np.any(keep):
                continue
            mesh.update_faces(keep)
            mesh.vertices = p[:, [0, 2, 1]] * [1, 1, -1]
            mesh.remove_unreferenced_vertices()
            merged.add_geometry(mesh)
    combined = cache.parent / ("gate-crop.glb" if gate_base else "reichstag-crop.glb")
    merged.export(combined)
    if gate_base:
        aerial = cache.parent / "gate-survey-normalized.ply"
        convert(combined, aerial, count=800000)
        replace_quadriga_ends(gate_base, aerial, output)
    else:
        convert(combined, output, count=1450000)


def replace_quadriga_ends(base, aerial, output):
    from plyfile import PlyData, PlyElement
    from scipy.spatial.transform import Rotation

    original = PlyData.read(base)["vertex"].data
    survey = PlyData.read(aerial)["vertex"].data.copy()
    # Fixed registration against the roof cornices in the terrestrial survey.
    # East-side photo registration disambiguates the two symmetric colonnade faces.
    span = 67.646204
    turn = Rotation.from_euler("z", 91.41527979, degrees=True)
    xyz = np.column_stack([survey[k] for k in "xyz"]) * span
    xyz = turn.apply(xyz) + [-3.10682227, -25.5603248, -0.37944729]
    x, y, z = xyz.T
    central = (abs(x + 4.75) < 6) & (abs(y + 23.75) < 6.8)
    include = central & (z > 20.78) & ((z < 22.1) | (z > 26))
    survey = survey[include]
    for axis, values in zip("xyz", xyz[include].T):
        survey[axis] = values
    for i in range(3):
        survey[f"scale_{i}"] += np.log(span)
    rotation = Rotation.from_quat(
        np.column_stack([survey[f"rot_{i}"] for i in range(4)]), scalar_first=True
    )
    for i, values in enumerate((turn * rotation).as_quat(scalar_first=True).T):
        survey[f"rot_{i}"] = values
    x, y, z = (original[k] for k in "xyz")
    central = (abs(x + 4.75) < 6.15) & (abs(y + 23.75) < 7)
    replace = central & (z > 20.89) & ((z < 22.1) | (z > 26))
    merged = np.concatenate([original[~replace], survey.astype(original.dtype)])
    PlyData([PlyElement.describe(merged, "vertex")]).write(output)
    print(
        f"Retained {sum(~replace)} terrestrial samples and added {len(survey)} aerial samples"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--gate-base",
        type=Path,
        help="Uncompressed photographic Gate splats in the existing scan frame",
    )
    build(**vars(parser.parse_args()))
