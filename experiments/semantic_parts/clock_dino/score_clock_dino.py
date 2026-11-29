"""Score Grounding DINO dial boxes against the fixed Clock Tower audit."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def iou(a, b):
    overlap_w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = overlap_w * overlap_h
    a_area = (a[2] - a[0]) * (a[3] - a[1])
    b_area = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (a_area + b_area - overlap) if overlap else 0.0


def match_dials(detections, references, box_score, match_iou):
    candidates = sorted(
        (item for item in detections if "clock" in item["label"].split()
         and item["score"] >= box_score), key=lambda item: -item["score"],
    )
    remaining = set(range(len(references)))
    matches = []
    false_positives = []
    for candidate in candidates:
        best_iou, index = max(
            ((iou(candidate["box"], references[i]), i) for i in remaining),
            default=(0.0, -1),
        )
        if best_iou >= match_iou:
            remaining.remove(index)
            matches.append({"reference_index": index, "iou": round(best_iou, 4)})
        else:
            false_positives.append(candidate)
    return {
        "matches": matches,
        "missed_references": sorted(remaining),
        "false_positives": false_positives,
    }


def audit_cohort(images, references, box_score, match_iou):
    by_image = {
        image["image"]: match_dials(
            image["detections"], references[image["image"]], box_score, match_iou,
        )
        for image in images
    }
    overlaps = [match["iou"] for row in by_image.values() for match in row["matches"]]
    match_count = len(overlaps)
    false_positives = sum(len(row["false_positives"]) for row in by_image.values())
    labelled = sum(len(references[name]) for name in by_image)
    oblique = {
        (name, i)
        for name in by_image for i, (x0, y0, x1, y1) in enumerate(references[name])
        if (x1 - x0) / (y1 - y0) < 0.6
    }
    oblique_matches = sum(
        (name, match["reference_index"]) in oblique
        for name, row in by_image.items() for match in row["matches"]
    )
    return {
        "images": len(by_image),
        "reference_dials": labelled,
        "matches": match_count,
        "false_positives": false_positives,
        "recall": round(match_count / labelled, 4),
        "precision": round(match_count / (match_count + false_positives), 4)
        if match_count + false_positives else None,
        "mean_matched_iou": round(mean(overlaps), 4) if overlaps else None,
        "narrow_reference_dials": len(oblique),
        "narrow_matches": oblique_matches,
        "by_image": by_image,
    }


def evaluate(run, audit):
    references = audit["reference_boxes"]
    all_cases = [(record["image"], record["arm"]) for record in run["images"]]
    if len(set(all_cases)) != len(all_cases):
        raise ValueError("Duplicate inference records")
    missing = {(key, arm) for key in references for arm in run["prompts"]} - set(all_cases)
    if missing:
        raise ValueError(f"Missing audit inputs {sorted(missing)}")
    scores = {}
    for name in ("primary_box_score", "diagnostic_box_score"):
        scores[name] = {}
        for arm in run["prompts"]:
            cohorts = {}
            for prefix in ("photo-", "render-"):
                images = [
                    record for record in run["images"]
                    if record["arm"] == arm and record["image"].startswith(prefix)
                    and record["image"] in references
                ]
                cohorts[prefix.rstrip("-")] = audit_cohort(
                    images, references, audit[name], audit["match_iou"],
                )
            scores[name][arm] = cohorts
    part_counts = Counter(
        item["label"]
        for record in run["images"]
        if record["image"].startswith("photo-") and record["arm"] == "tower_parts"
        for item in record["detections"]
        if item["score"] >= audit["primary_box_score"]
    )
    return {
        "method": "Score-descending one-to-one matching using reference boxes and IoU",
        "match_iou": audit["match_iou"],
        "box_scores": {key: audit[key] for key in scores},
        "narrow_box_width_over_height": 0.6,
        "unvalidated_multi_part_photo_detection_counts": dict(sorted(part_counts.items())),
        "scores": scores,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("predictions", type=Path)
    cli.add_argument("references", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = evaluate(
        json.loads(args.predictions.read_text()), json.loads(args.references.read_text()),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
