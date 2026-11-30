"""Reduce tangent footprint across the open edges of the measured scan."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from compare_sampling import load_mesh, read_rows, write_rows

here = Path(__file__).parent
triangles, _ = load_mesh(here / "trevi-bandera.glb")
raw = np.ascontiguousarray(triangles[:, :, :3].reshape(-1, 3))
# A texture-atlas UV split can duplicate the same geometric vertex in a GLB.
# Weld exact shared coordinates for the topology query only.
_, indices = np.unique(raw.view("V12").ravel(), return_inverse=True)
indices = indices.reshape(-1, 3)
edges = np.sort(np.stack([indices[:, [0, 1]], indices[:, [1, 2]], indices[:, [2, 0]]], axis=1), axis=2)
edges, counts = np.unique(edges.reshape(-1, 2), axis=0, return_counts=True)
vertices = np.empty((int(indices.max()) + 1, 3), dtype="f")
vertices[indices.ravel()] = raw
boundary = vertices[edges[(counts == 1) & (edges[:, 0] != edges[:, 1])]]
tree = cKDTree(boundary.mean(axis=1))
rows = read_rows(here / "native-poisson-local.ply")
xyz = rows[:, :3]
spacing = np.sqrt(1887.8304418176738 / len(rows))
limited = 0
for start in range(0, len(rows), 8192):
    part = slice(start, start + 8192)
    _, ids = tree.query(xyz[part], k=16, distance_upper_bound=.18, workers=4)
    seg = boundary[np.minimum(ids, len(boundary)-1)]
    direction = seg[:, :, 1] - seg[:, :, 0]
    relative = xyz[part, None] - seg[:, :, 0]
    projection = (direction * relative).sum(axis=2) / (direction ** 2).sum(axis=2)
    distances = np.linalg.norm(relative - np.clip(projection, 0, 1)[:, :, None] * direction, axis=2)
    nearest = np.where(ids < len(boundary), distances, np.inf).min(axis=1)
    sigma = np.exp(rows[part, 7])
    cap = .48 * spacing + .31 * nearest
    limited += int((cap < sigma).sum())
    rows[part, 7:9] = np.log(np.minimum(cap, sigma))[:, None]
write_rows(here / "native-poisson-guarded.ply", rows)
summary = {"open_edges": len(boundary), "splats_narrowed": limited}
(here / "boundary_guard.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
