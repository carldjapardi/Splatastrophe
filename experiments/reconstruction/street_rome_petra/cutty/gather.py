"""Restore the six dated training and evaluation panoramas to the working directory."""

import json
from pathlib import Path

from pipeline.reconstruction.streetview import (
    StreetView,
    credential,
    google_authored,
    load_panorama,
)


def panorama(api, index, row):
    hits = api.survey([dict(name=str(index), lat=row["lat"], lng=row["lng"])], 2)
    for pano_id, entry in hits.items():
        meta = entry["metadata"]
        if google_authored(meta.get("copyright")) and all(
            meta.get(k) == row[k] for k in ("lat", "lng", "heading", "date")
        ):
            return pano_id, meta
    raise ValueError(f"Recorded Greenwich camera {index} unavailable")


if __name__ == "__main__":
    api = StreetView(credential(None))
    for index, row in enumerate(
        json.loads(Path(__file__).with_name("captures.json").read_text())
    ):
        pano_id, meta = panorama(api, index, row)
        load_panorama(api, pano_id, meta, 3).save(f"p{index:02}.jpg", quality=94)
