"""Restore two high-resolution detail images for the Greenwich hull."""

import json
from pathlib import Path

from gather import panorama
from pipeline.reconstruction.streetview import StreetView, credential, load_panorama

rows = json.loads(Path(__file__).with_name("captures.json").read_text())
api = StreetView(credential(None))
for index in (0, 2):
    pano_id, meta = panorama(api, index, rows[index])
    load_panorama(api, pano_id, meta, 4).save(f"high{index}.jpg", quality=96)
