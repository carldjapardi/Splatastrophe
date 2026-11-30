"""Verify the earthquake membership map against the actual packed landmark."""
import gzip
import hashlib
import json
from pathlib import Path
import struct
import unittest


class WestmountFragmentsTest(unittest.TestCase):
    def test_packed_memberships(self):
        root = Path(__file__).resolve().parents[1] / "web"
        entries = json.loads((root / "public/catalog.json").read_text())["buildings"]
        asset = next(entry["asset"] for entry in entries if entry["id"] == "westmount-city-hall")
        surface = (root / "public" / asset).read_bytes()
        data = gzip.decompress((root / "src/playground/westmountFragments.wfr").read_bytes())
        magic, count, pieces = struct.unpack_from("<4sII", data)
        self.assertEqual(magic, b"WFR2")
        self.assertEqual(data[12:44], hashlib.sha256(surface).digest())
        offset = 44 + 48 * pieces
        self.assertEqual(len(data), offset + 4 * count)
        parent_of = {}
        for parent, chip in struct.iter_unpack("<HH", memoryview(data)[offset:]):
            if max(parent, chip) >= pieces or parent_of.setdefault(chip, parent) != parent:
                self.fail("A chip crosses fragment boundaries or has an invalid index")
        self.assertTrue(any(chip != parent for chip, parent in parent_of.items()))
        records = list(struct.iter_unpack("<12f", data[44:offset]))
        for record in records:
            for below in record[8:]:
                if below >= 0:
                    self.assertLess(records[int(below)][2], record[2])
