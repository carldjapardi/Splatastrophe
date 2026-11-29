"""Fuse prompted 2D part cues into the source order of the Clock Tower PLY."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation


def image_mask(rgb, annotation, predictor=None):
    # The orbit render uses black transparent-background pixels. Keep small
    # intensity variations in the stone by filling holes in its outer contour.
    foreground = (rgb.max(axis=2) > 18).astype(np.uint8)
    found, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(found, key=cv2.contourArea)
    silhouette = cv2.drawContours(np.zeros_like(foreground), [largest], -1, 1, cv2.FILLED)
    roof, lantern, base = annotation["cuts"]
    parts = np.full(silhouette.shape, 4, dtype=np.uint8)
    parts[:roof] = 1
    parts[roof:lantern] = 2
    parts[base:] = 5
    parts[silhouette == 0] = 0
    prompt_scores = []
    if predictor is not None:
        predictor.set_image(rgb)
    for box in annotation["dial_boxes"]:
        x0, y0, x1, y1 = box
        center = ((x0+x1)//2, (y0+y1)//2)
        if predictor is None:
            shape = np.zeros_like(parts)
            cv2.ellipse(shape, center, ((x1-x0)//2, (y1-y0)//2), 0, 0, 360, 1, -1)
            region = shape > 0
        else:
            masks, scores, _ = predictor.predict(
                point_coords=np.array([center], dtype=np.float32),
                point_labels=np.ones(1, dtype=np.int32),
                box=np.array(box, dtype=np.float32),
                multimask_output=True,
            )
            support = np.zeros_like(parts, dtype=bool)
            support[y0:y1+1, x0:x1+1] = True
            masks = masks.astype(bool)
            fractions = (masks & support).sum(axis=(1, 2)) / support.sum()
            plausible = (fractions > 0.25) & (fractions < 0.96)
            if not np.any(plausible):
                raise RuntimeError(f"SAM returned no dial-sized mask for {box}: {fractions}")
            selected = int(np.argmax(np.where(plausible, scores, -1)))
            region = masks[selected] & support
            prompt_scores.append(float(scores[selected]))
        parts[region & (parts == 4)] = 3
    return parts, prompt_scores


def project(points, frame):
    camera = np.asarray(frame["transform_matrix"], dtype=np.float32)
    relative = points - camera[:3, 3]
    orientation = camera[:3, :3] @ np.diag([1, -1, -1]).astype(np.float32)
    projected = relative @ orientation
    depth = projected[:, 2]
    near = depth > .01
    safe_depth = np.where(near, depth, 1)
    x = np.rint(frame["fl_x"] * projected[:, 0] / safe_depth + frame["cx"]).astype(np.int32)
    y = np.rint(frame["fl_y"] * projected[:, 1] / safe_depth + frame["cy"]).astype(np.int32)
    valid = near & (x >= 0) & (x < frame["w"]) & (y >= 0) & (y < frame["h"])
    return np.flatnonzero(valid), x, y, depth, -relative


def visible_samples(points, normals, frame):
    indices, x, y, depth, toward_camera = project(points, frame)
    inv = np.zeros((frame["h"], frame["w"]), dtype=np.float32)
    np.maximum.at(inv, (y[indices], x[indices]), 1/depth[indices])
    surrounding_depth = cv2.dilate(inv, np.ones((3, 3), np.uint8))
    nearest = 1/np.maximum(surrounding_depth[y[indices], x[indices]], 1e-8)
    on_surface = depth[indices] <= nearest + .011
    indices = indices[on_surface]
    directions = toward_camera[indices]
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    facing = np.clip((normals[indices]*directions).sum(axis=1), 0, 1)
    return indices, x[indices], y[indices], .15 + .85*facing**2


def view_image(directory, index):
    with Image.open(directory/f"eval-render-{index:05d}.png") as image:
        return np.asarray(image.convert("RGB"))


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--cameras", required=True, type=Path)
    parser.add_argument("--renders", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--sam", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    predictor = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(args.sam),
        device=args.device, apply_postprocessing=False,
    ))
    annotations = json.loads(args.annotations.read_text())
    frames = {}
    for frame in json.loads(args.cameras.read_text())["frames"]:
        stem = Path(frame["file_path"]).stem
        if stem.startswith("eval_"):
            if any(frame.get(key, 0) for key in ("k1", "k2", "k3", "p1", "p2")):
                raise ValueError("The visibility calculation requires the undistorted orbit cameras")
            frames[int(stem.rsplit("_", 1)[1])] = frame
    ply = PlyData.read(str(args.source))["vertex"].data.copy()
    points = np.column_stack([ply[k] for k in "xyz"])
    quaternions = np.column_stack([ply[f"rot_{i}"] for i in range(4)])
    normals = Rotation.from_quat(quaternions, scalar_first=True).as_matrix()[:, :, 2].astype(np.float32)
    votes = np.zeros((len(points), len(annotations["palette"])), dtype=np.float32)
    prompt_scores = {}
    with torch.inference_mode():
        for key, annotation in annotations["training"].items():
            index = int(key)
            part_map, scores = image_mask(view_image(args.renders, index), annotation, predictor)
            i, x, y, weight = visible_samples(points, normals, frames[index])
            labels = part_map[y, x]
            valid = labels != 0
            votes[i[valid], labels[valid]] += weight[valid]
            prompt_scores[key] = scores
    confidence = votes.max(axis=1) / np.maximum(votes.sum(axis=1), 1e-8)
    labels = votes.argmax(axis=1).astype(np.uint8)
    labels[confidence < .6] = 0
    audit = []
    for key, annotation in annotations["audit"].items():
        index = int(key)
        reference, _ = image_mask(view_image(args.renders, index), annotation)
        i, x, y, _ = visible_samples(points, normals, frames[index])
        expected = reference[y, x]
        valid = expected != 0
        actual, expected = labels[i[valid]], expected[valid]
        agreement = float(np.mean(actual == expected))
        iou = {}
        for label, color in enumerate(annotations["palette"][1:], start=1):
            a, e = actual == label, expected == label
            union = int(np.sum(a | e))
            iou[color["id"]] = float(np.sum(a & e)/union) if union else None
        audit.append({"view": index, "scored_visible_centers": len(actual),
                      "agreement_including_unassigned": agreement, "part_iou": iou})
    palette = np.array([p["color"] for p in annotations["palette"]], dtype=np.float32)/255
    coefficient = .28209479177387814
    color = np.stack([ply[f"f_dc_{i}"] for i in range(3)], axis=1)*coefficient + .5
    luminance = np.clip(color @ np.array([.2126, .7152, .0722]), 0, 1)
    recolored = np.clip(palette[labels]*(.58+.48*luminance[:, None]) + .10*color, 0, 1)
    for i in range(3):
        ply[f"f_dc_{i}"] = (recolored[:, i]-.5)/coefficient
    PlyData([PlyElement.describe(ply, "vertex")]).write(str(args.output/"labeled.ply"))
    (args.output/"source-ordered-labels.u8.gz").write_bytes(gzip.compress(labels.tobytes(), mtime=0))
    report = {
        "source_ply_sha256": hash_file(args.source),
        "mask_checkpoint_sha256": hash_file(args.sam),
        "label_encoding": "One uint8 palette index per input PLY vertex, before SOG reordering.",
        "label_counts": {p["id"]: int(np.sum(labels == i)) for i, p in enumerate(annotations["palette"])},
        "minimum_vote_share": .6,
        "sam_prompt_scores": prompt_scores,
        "withheld_orbit_audit": audit,
        "audit_scope": "Reference cuts and ellipses drawn on rendered viewpoints by Codex. These reference marks are approximate and were not used to fuse the labels.",
    }
    (args.output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
