#!/usr/bin/env python3
"""Assign each packed SOG splat to its nearest sand-castle clump.

splat-transform Morton-sorts Gaussians when it writes a .sog, and PlayCanvas
exposes that packed order as splat.index. Clump ids must be generated from
the decoded SOG means, not from the source PLY order, or each rigid body
appears to grab random blobs from across the whole castle.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public" / "models"
DEFAULT_SOG = PUBLIC / "sand-castle-surface-aeb06885b0a1.sog"
DEFAULT_LAYOUT = PUBLIC / "sand-castle-clumps.json"
DEFAULT_IDS = PUBLIC / "sand-castle-clump-ids.bin"


def decode_sog_means(sog_path: Path) -> np.ndarray:
    """World-space centers in the same order PlayCanvas uses for splat.index."""
    with zipfile.ZipFile(sog_path) as archive:
        meta = json.loads(archive.read("meta.json"))
        means_l = np.asarray(Image.open(io.BytesIO(archive.read("means_l.webp"))))
        means_u = np.asarray(Image.open(io.BytesIO(archive.read("means_u.webp"))))
    count = int(meta["count"])
    lo = means_l.reshape(-1, means_l.shape[-1])[:count, :3].astype(np.uint16)
    hi = means_u.reshape(-1, means_u.shape[-1])[:count, :3].astype(np.uint16)
    mins = np.asarray(meta["means"]["mins"], dtype=np.float64)
    maxs = np.asarray(meta["means"]["maxs"], dtype=np.float64)
    # Matches PlayCanvas GSplatSogIterator: 16-bit lerp, then signed expm1.
    coded = mins + (maxs - mins) * (((hi << 8) + lo) / 65535.0)
    return np.sign(coded) * (np.exp(np.abs(coded)) - 1)


def nearest_clump_ids(points: np.ndarray, clump_positions: np.ndarray, chunk: int = 4096) -> np.ndarray:
    ids = np.empty(len(points), dtype=np.uint16)
    for start in range(0, len(points), chunk):
        end = min(start + chunk, len(points))
        delta = points[start:end, None, :] - clump_positions[None, :, :]
        ids[start:end] = np.einsum("ijk,ijk->ij", delta, delta).argmin(axis=1)
    return ids


def mapping_report(points: np.ndarray, clump_positions: np.ndarray, ids: np.ndarray, half_extent: float) -> dict:
    if len(ids) != len(points):
        raise ValueError(f"clump id count {len(ids)} does not match SOG splat count {len(points)}")
    if ids.min() < 0 or ids.max() >= len(clump_positions):
        raise ValueError("clump id is outside the layout")
    offsets = points - clump_positions[ids]
    distances = np.linalg.norm(offsets, axis=1)
    counts = np.bincount(ids, minlength=len(clump_positions))
    max_per = np.zeros(len(clump_positions), dtype=np.float64)
    np.maximum.at(max_per, ids, distances)
    spans = []
    for clump, count in enumerate(counts):
        if count == 0:
            spans.append(0.0)
            continue
        pts = points[ids == clump]
        spans.append(float((pts.max(0) - pts.min(0)).max()))
    spans = np.asarray(spans)
    sog_min = points.min(0)
    sog_max = points.max(0)
    sog_span = sog_max - sog_min
    clump_size = 2 * half_extent
    return {
        "splatCount": int(len(points)),
        "clumpCount": int(len(clump_positions)),
        "clumpsUsed": int((counts > 0).sum()),
        "emptyClumps": int((counts == 0).sum()),
        "minSplatsPerClump": int(counts.min()),
        "medianSplatsPerClump": float(np.median(counts)),
        "maxSplatsPerClump": int(counts.max()),
        "medianDistance": float(np.median(distances)),
        "p95Distance": float(np.percentile(distances, 95)),
        "maxDistance": float(distances.max()),
        "fractionWithin1m": float((distances <= 1.0).mean()),
        "clumpsWithMaxDistanceOver1m": int((max_per > 1.0).sum()),
        "medianClumpSplatSpan": float(np.median(spans[counts > 0])),
        "maxClumpSplatSpan": float(spans.max()),
        "sogBoundsMin": sog_min.tolist(),
        "sogBoundsMax": sog_max.tolist(),
        "sogSpan": sog_span.tolist(),
        "clumpSize": clump_size,
        "clumpSizeOverHeight": clump_size / float(sog_span[2]),
        "clumpSizeOverFootprint": clump_size / float(max(sog_span[0], sog_span[1])),
    }


def load_layout(path: Path) -> tuple[np.ndarray, float]:
    layout = json.loads(path.read_text())
    positions = np.asarray([clump["position"] for clump in layout["clumps"]], dtype=np.float64)
    half = float(layout["halfExtents"][0])
    return positions, half


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sog", type=Path, default=DEFAULT_SOG)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--write", action="store_true", help="rewrite the clump-id map")
    parser.add_argument("--report-only", action="store_true", help="print stats for the existing map")
    args = parser.parse_args(argv)

    points = decode_sog_means(args.sog)
    clump_positions, half = load_layout(args.layout)
    if args.report_only:
        ids = np.fromfile(args.out, dtype=np.uint16)
    else:
        ids = nearest_clump_ids(points, clump_positions)
        if args.write:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            ids.tofile(args.out)
    report = mapping_report(points, clump_positions, ids, half)
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
