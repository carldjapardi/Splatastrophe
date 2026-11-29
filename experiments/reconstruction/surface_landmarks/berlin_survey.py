"""Sample the 2025 Berlin aerial survey at the Reichstag from fixed georeferenced tiles."""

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


def build(cache, output):
    manifest = json.loads(
        Path(__file__).with_name("reichstag-aerial-tiles.json").read_text()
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
    combined = cache.parent / "reichstag-crop.glb"
    merged.export(combined)
    convert(combined, output, count=1450000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    build(**vars(parser.parse_args()))
