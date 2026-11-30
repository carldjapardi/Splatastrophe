"""Restore Tōdai-ji pond roof crops from their three registered panorama cameras."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline.reconstruction.streetview import StreetView, credential, google_authored


def roof_crop(api, pano, view):
    camera = view["camera"]
    pitch = np.deg2rad(view["pitch"])
    yaw = np.deg2rad(view["heading"] - camera["heading"])
    right = (np.arange(1440) / 4 + 220 - 383.5) / view["focal"]
    up = -(np.arange(960) / 4 + 215 - 383.5) / view["focal"]
    right, up = np.meshgrid(right, up)
    raised = up * np.cos(pitch) + np.sin(pitch)
    forward = np.cos(pitch) - up * np.sin(pitch)
    u = ((yaw + np.arctan2(right, forward)) / (2 * np.pi) + 0.5) * camera[
        "imageWidth"
    ] - 0.5
    u %= camera["imageWidth"]
    v = (0.5 - np.arctan2(raised, np.hypot(right, forward)) / np.pi) * camera[
        "imageHeight"
    ] - 0.5
    left, right_tile = int(u.min()) // 512, int(u.max()) // 512
    top, bottom = int(v.min()) // 512, int(v.max()) // 512
    canvas = np.zeros(
        ((bottom - top + 1) * 512, (right_tile - left + 1) * 512, 3), np.uint8
    )

    def read_tile(indices):
        x, y = indices
        raw = api.request(f"streetview/tiles/5/{x}/{y}", {"panoId": pano}, binary=True)
        return x, y, np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))

    tiles = [
        (x, y) for x in range(left, right_tile + 1) for y in range(top, bottom + 1)
    ]
    with ThreadPoolExecutor(4) as pool:
        for x, y, image in pool.map(read_tile, tiles):
            col, row = (x - left) * 512, (y - top) * 512
            canvas[row : row + image.shape[0], col : col + image.shape[1]] = image
    return cv2.remap(
        canvas,
        (u - left * 512).astype("f"),
        (v - top * 512).astype("f"),
        cv2.INTER_CUBIC,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(exist_ok=True, parents=True)
    spec = json.loads(Path(__file__).with_name("nara-temple.json").read_text())
    api = StreetView(credential(None))
    for which, view in spec["sources"].items():
        camera = view["camera"]
        candidates = api.survey(
            [dict(name=which, lat=camera["lat"], lng=camera["lng"])], 2
        )
        pano = next(
            (
                p
                for p, r in candidates.items()
                if google_authored(r["metadata"].get("copyright"))
                and all(
                    r["metadata"].get(k) == camera[k]
                    for k in (
                        "lat",
                        "lng",
                        "date",
                        "heading",
                        "imageWidth",
                        "imageHeight",
                    )
                )
            ),
            None,
        )
        if pano is None:
            raise ValueError(f"Recorded panorama {which} is no longer available")
        Image.fromarray(roof_crop(api, pano, view)).save(output / f"roof{which}.png")


if __name__ == "__main__":
    main()
