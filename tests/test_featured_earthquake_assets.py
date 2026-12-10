"""Verify the catalog uses matching geometry, structural layouts, and body maps."""
from hashlib import sha256
import json
from pathlib import Path
from struct import iter_unpack
import unittest
from zipfile import ZipFile


class FeaturedEarthquakeAssetsTest(unittest.TestCase):
    def test_release_assets_match_catalog_and_body_indices(self):
        public = Path(__file__).resolve().parents[1] / "web/public"
        entries = json.loads((public / "catalog.json").read_text())["buildings"]
        for landmark in ("montreal-clock-tower", "westmount-city-hall"):
            with self.subTest(landmark=landmark):
                entry = next(entry for entry in entries if entry["id"] == landmark)
                model = public / entry["asset"]
                self.assertTrue(model.stem.endswith(sha256(model.read_bytes()).hexdigest()[:12]))
                physics = entry["physics"]
                self.assertEqual(physics["kind"], "structural-parts")
                layout = json.loads((public / physics["layout"]).read_text())
                self.assertEqual(layout["asset"], entry["asset"])
                with ZipFile(model) as archive:
                    count = json.loads(archive.read("meta.json"))["count"]
                body_ids = (public / physics["splatIds"]).read_bytes()
                self.assertEqual(len(body_ids), count * 2)
                last_used_body = max(body for (body,) in iter_unpack("<H", body_ids))
                self.assertGreater(last_used_body, 0)
                self.assertLessEqual(last_used_body, len(layout["parts"]))
