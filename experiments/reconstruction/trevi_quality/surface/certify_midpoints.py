"""Certify gap-filling samples farther from the native scan than a fixed tolerance."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point
from compare_sampling import load_mesh, read_rows, approximate_surface_distance

here = Path(__file__).parent
triangles, _ = load_mesh(here / "trevi-bandera.glb")
xyz = triangles[:, :, :3]
centers = xyz.mean(axis=1)
extent = np.linalg.norm(xyz - centers[:, None], axis=2).max(axis=1)
tree = cKDTree(centers)
base = read_rows(here / "native-random.ply")
added = read_rows(here / "native-westmount-infill.ply")[len(base):, :3]
distance = approximate_surface_distance(added, triangles)
probes = added[distance > .04]
certified = []
query_radius = float(.04001 + extent.max())
for point in probes:
    possible = np.asarray(tree.query_ball_point(point, r=query_radius), dtype=np.int32)
    candidate = possible[np.linalg.norm(point - centers[possible], axis=1) <= .04001 + extent[possible]]
    nearest = closest_point(xyz[candidate], np.broadcast_to(point, (len(candidate), 3)))
    if (np.linalg.norm(nearest - point, axis=1) > .040001).all():
        certified.append(point)
(np.array(certified).astype("f")).tofile(here / "off_surface_westmount_points.bin")
summary = {"count": len(certified), "added_count": len(added), "tolerance": .04, "method": "sphere-bounded search over all scan triangles"}
(here / "certified_infill.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
