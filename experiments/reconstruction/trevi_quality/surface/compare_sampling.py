"""Reproduce a controlled direct-atlas Trevi mesh sampling experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import trimesh

from experiments.reconstruction.westmount_surface.fill_gaps import FIELDS, infill
from experiments.reconstruction.westmount_surface.sample_surface import export, sample_triangles


def load_mesh(source):
    scene = trimesh.load_scene(source, process=False)
    basis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype="f")
    batches = []
    atlas = None
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        image = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
        if atlas is not None and not np.array_equal(image, atlas):
            raise ValueError("Trevi scan replay requires one texture atlas")
        atlas = image
        xyz = trimesh.transform_points(mesh.vertices, transform).astype("f") @ basis.T
        tri = np.column_stack((xyz, mesh.visual.uv)).astype("f")[mesh.faces]
        xyz = tri[:, :, :3]
        keep = ((xyz >= [-14.3, -17, -7.5]) & (xyz <= [15.2, 17, 17.6])).all(axis=(1, 2))
        keep &= np.linalg.norm(xyz - np.roll(xyz, 1, axis=1), axis=2).max(axis=1) <= .35
        batches.append(tri[keep])
    triangles = np.concatenate(batches)
    triangles[:, :, 2] += 7.5
    if atlas is None or not len(triangles):
        raise ValueError("Trevi replay needs a textured triangulated scan")
    return triangles, atlas


def texture(points, atlas):
    height, width = atlas.shape[:2]
    u = np.clip(points[:, 3], 0, 1) * (width - 1)
    v = (1 - np.clip(points[:, 4], 0, 1)) * (height - 1)
    x0, y0 = u.astype(int), v.astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = (u - x0)[:, None], (v - y0)[:, None]
    top = (1 - dx) * atlas[y0, x0] + dx * atlas[y0, x1]
    bottom = (1 - dx) * atlas[y1, x0] + dx * atlas[y1, x1]
    return np.column_stack((points[:, :3], ((1 - dy) * top + dy * bottom) / 255)).astype("f")


def poisson_samples(triangles, area, count, seed):
    radius = .74 * np.sqrt(area / count)
    positions, orientations = [], []
    size = 0
    for batch in range(12):
        points, normals, _ = sample_triangles(triangles, count, seed + batch)
        if size:
            tree = cKDTree(np.concatenate(positions)[:, :3])
            distance, _ = tree.query(points[:, :3], distance_upper_bound=radius, workers=4)
            points, normals = points[np.isinf(distance)], normals[np.isinf(distance)]
        pairs = cKDTree(points[:, :3]).query_pairs(radius, output_type="ndarray")
        successors = csr_matrix(
            (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
            shape=(len(points), len(points)),
        )
        accepted = np.ones(len(points), dtype=bool)
        for i in range(len(points)):
            if accepted[i]:
                accepted[successors.indices[successors.indptr[i]:successors.indptr[i + 1]]] = False
        positions.append(points[accepted][:count - size])
        orientations.append(normals[accepted][:count - size])
        size += len(positions[-1])
        print(f"Poisson batch {batch + 1}: {size:,}/{count:,}", flush=True)
        if size == count:
            return np.concatenate(positions), np.concatenate(orientations), radius
    raise ValueError(f"Poisson sampling stopped at {size:,} of {count:,} requested points")


def bounded_tangent_sigma(points, normals, area):
    xyz = points[:, :3]
    spacing = np.sqrt(area / len(points))
    tree = cKDTree(xyz)
    result = np.empty(len(points), "f")
    for start in range(0, len(points), 16384):
        part = slice(start, start + 16384)
        dist, neighbors = tree.query(xyz[part], k=16, workers=4)
        chord = xyz[neighbors] - xyz[part, None]
        base_normal = normals[part, None]
        normal_dot = (normals[neighbors] * base_normal).sum(axis=2)
        plane_height = np.abs((chord * base_normal).sum(axis=2))
        compatible = (np.abs(normal_dot) > .8) & (plane_height < .30 * dist)
        distances = np.sort(np.where(compatible, dist, np.inf), axis=1)
        local_spacing = distances[:, 5] * np.sqrt(np.pi / 5)
        # Curvature and edges can leave fewer compatible neighbors. Preserve the
        # baseline footprint there instead of widening across unsupported space.
        local_spacing[~np.isfinite(local_spacing)] = spacing
        result[part] = np.clip(.61 * local_spacing, .52 * spacing, .74 * spacing)
    return result


def read_rows(path):
    with path.open("rb") as file:
        for line in file:
            if line.rstrip() == b"end_header":
                break
        return np.fromfile(file, dtype="<f4").reshape(-1, len(FIELDS))


def write_rows(path, rows):
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}"]
    header.extend(f"property float {field}" for field in FIELDS)
    with path.open("wb") as file:
        file.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        rows.astype("<f4", copy=False).tofile(file)


def point_metrics(rows, probe):
    tree = cKDTree(rows[:, :3])
    near, _ = tree.query(rows[:, :3], k=2, workers=4)
    near = near[:, 1]
    d, j = tree.query(probe[:, :3], k=1, workers=4)
    sigma = np.exp(rows[j, 7])
    return {
        "count": len(rows),
        "nn_min": float(near.min()),
        "nn_cv": float(near.std() / near.mean()),
        "nn_p05_p50_p95": np.quantile(near, [.05, .5, .95]).tolist(),
        "area_probe_p50_p95_p99_distance": np.quantile(d, [.5, .95, .99]).tolist(),
        "area_probe_beyond_point_tangent_sigma_fraction": float(np.mean(d > sigma)),
        "tangent_sigma_p05_p50_p95": np.quantile(np.exp(rows[:, 7]), [.05, .5, .95]).tolist(),
    }


def approximate_surface_distance(points, triangles):
    # The 32 nearest centroids give an upper bound on exact mesh distance.
    # Retain this as an indicative metric for unconstrained chord midpoints.
    xyz = triangles[:, :, :3]
    tree = cKDTree(xyz.mean(axis=1))
    estimates = []
    for start in range(0, len(points), 8192):
        part = points[start:start + 8192]
        _, ids = tree.query(part, k=32, workers=4)
        repeated = np.repeat(part, 32, axis=0)
        nearest = trimesh.triangles.closest_point(xyz[ids].reshape(-1, 3, 3), repeated)
        distance = np.linalg.norm(nearest - repeated, axis=1).reshape(-1, 32).min(axis=1)
        estimates.append(distance)
    return np.concatenate(estimates)


def run(source, out, count, seed):
    out.mkdir(parents=True, exist_ok=True)
    triangles, atlas = load_mesh(source)
    random, random_normals, area = sample_triangles(triangles, count, seed)
    poisson, poisson_normals, radius = poisson_samples(triangles, area, count, seed)
    probe, _, _ = sample_triangles(triangles, 250_000, seed + 101)
    metrics = {"area": area, "triangles": len(triangles), "poisson_radius": radius, "seed": seed}
    for label, points, normals in (("random", random, random_normals), ("poisson", poisson, poisson_normals)):
        path = out / f"native-{label}.ply"
        export(texture(points, atlas), normals, area, path, normal_sigma=.00035 * 25.1 / 3.03)
        rows = read_rows(path)
        metrics[label] = point_metrics(rows, probe)
        if label == "poisson":
            assert metrics[label]["nn_min"] >= radius - 1e-6
            rows[:, 7:9] = np.log(bounded_tangent_sigma(points, normals, area))[:, None]
            write_rows(out / "native-poisson-local.ply", rows)
            metrics["poisson_local"] = point_metrics(rows, probe)
        else:
            filled = infill(rows)
            write_rows(out / "native-westmount-infill.ply", filled)
            metrics["westmount_infill"] = point_metrics(filled, probe)
            d = approximate_surface_distance(filled[len(rows):, :3], triangles)
            metrics["westmount_infill"]["added_mesh_distance_upper_bound_p50_p95_p99"] = np.quantile(d, [.5, .95, .99]).tolist()
            metrics["westmount_infill"]["added_mesh_distance_upper_bound_gt_.04"] = int((d > .04).sum())
    (out / "sampling.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=20261128)
    run(**vars(parser.parse_args()))
