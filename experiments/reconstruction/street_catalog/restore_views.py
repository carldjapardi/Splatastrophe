"""Restore target-oriented New York images using the checked capture metadata."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np

from pipeline.reconstruction.streetview import (
    StreetView,
    credential,
    google_authored,
    load_panorama,
)


def target_crop(image, metadata, size=768):
    """Sample the camera rays of the recorded square crop in the decoded panorama."""
    pitch = math.radians(metadata["pitch"])
    yaw = math.radians(metadata["heading"] - metadata["camera"]["heading"])
    pixels = (np.arange(size, dtype=np.float32) + 0.5 - size / 2) / metadata["focal"]
    right, up = np.meshgrid(pixels, -pixels)
    raised = up * np.cos(pitch) + np.sin(pitch)
    forward = np.cos(pitch) - up * np.sin(pitch)
    u = ((yaw + np.arctan2(right, forward)) / (2 * np.pi) + 0.5) * image.shape[1] - 0.5
    v = (0.5 - np.arctan2(raised, np.hypot(right, forward)) / np.pi) * image.shape[
        0
    ] - 0.5
    return cv2.remap(
        image,
        u.astype("f"),
        v.astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    captures = json.loads(Path(__file__).with_name("new-york-cameras.json").read_text())
    api = StreetView(credential(None))
    for site, views in captures.items():
        directory = args.output / site
        directory.mkdir(exist_ok=True, parents=True)
        for view in views:
            out = directory / view["view"]
            if (
                out.exists()
                and hashlib.sha256(out.read_bytes()).hexdigest() == view["sha256"]
                and out.with_suffix(".json").is_file()
            ):
                continue
            ref = view["camera"]
            matches = api.survey(
                [dict(name=out.stem, lat=ref["lat"], lng=ref["lng"])], 2
            )
            found = next(
                (
                    (pano, rec["metadata"])
                    for pano, rec in matches.items()
                    if google_authored(rec["metadata"].get("copyright"))
                    and all(
                        rec["metadata"].get(k) == ref.get(k)
                        for k in ("date", "lat", "lng", "heading")
                    )
                ),
                None,
            )
            if found is None:
                raise ValueError(f"Archived camera unavailable at {site}/{out.stem}")
            pano, record = found
            photo = io.BytesIO()
            load_panorama(api, pano, record, 3).save(photo, format="JPEG", quality=96)
            if hashlib.sha256(photo.getvalue()).hexdigest() != view["panorama_sha256"]:
                raise ValueError(
                    f"Panorama bytes changed at {site}/{out.stem}; use the archived capture"
                )
            image = cv2.imdecode(
                np.frombuffer(photo.getvalue(), np.uint8), cv2.IMREAD_COLOR
            )
            ok, encoded = cv2.imencode(".jpg", target_crop(image, view))
            if not ok or hashlib.sha256(encoded).hexdigest() != view["sha256"]:
                raise ValueError(
                    f"Unable to reproduce {site}/{out.stem} with this image codec"
                )
            out.write_bytes(encoded.tobytes())
            out.with_suffix(".json").write_text(json.dumps(view, indent=2))


if __name__ == "__main__":
    main()
