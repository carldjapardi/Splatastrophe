import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from pipeline.reconstruction.streetview import (
    GOOGLE_ATTRIBUTION,
    StreetView,
    google_authored,
    main,
    tile_grid,
)


def response(payload, status=200):
    return SimpleNamespace(
        returncode=0, stdout=json.dumps(payload).encode() + f"\n{status}".encode()
    )


class StreetViewTest(unittest.TestCase):
    def test_exact_google_credit_formats(self):
        for credit in (GOOGLE_ATTRIBUTION, "© 2026 Google", "© Google"):
            self.assertTrue(google_authored(credit))
        for credit in (None, "Google Maps contributor", "© 2026 Google, third party"):
            self.assertFalse(google_authored(credit))

    def test_deduplicates_stations_and_keeps_credentials_out_of_process_arguments(self):
        calls = []

        def request(arguments, *, input, capture_output, check):
            self.assertNotIn("test-key", arguments)
            self.assertNotIn("test-session", arguments)
            self.assertTrue(capture_output)
            self.assertFalse(check)
            config = input.decode().splitlines()
            url = urlsplit(json.loads(config[0].split(" = ", 1)[1]))
            self.assertEqual(url.hostname, "tile.googleapis.com")
            query = parse_qs(url.query)
            self.assertEqual(query["key"], ["test-key"])
            calls.append(url.path)
            if url.path.endswith("/createSession"):
                body = json.loads(json.loads(config[-1].split(" = ", 1)[1]))
                self.assertEqual(body["mapType"], "streetview")
                return response({"session": "test-session"})
            self.assertEqual(query["session"], ["test-session"])
            if url.path.endswith("/panoIds"):
                return response({"panoIds": ["same", "same", ""]})
            self.assertEqual(query["panoId"], ["same"])
            return response({"lat": 41.9, "lng": 12.48})

        stations = [
            {"name": name, "lat": 41.9, "lng": 12.48} for name in ("A", "B", "C")
        ]
        with patch(
            "pipeline.reconstruction.streetview.subprocess.run", side_effect=request
        ):
            survey = StreetView("test-key").survey(stations, 12)
        self.assertEqual(survey["same"]["stations"], ["A", "B"])
        self.assertEqual(len(calls), 3)

    def test_redacts_google_credentials_in_an_error_and_counts_partial_tiles(self):
        reply = response({"error": {"message": "Rejected test-key"}}, 403)
        with (
            patch(
                "pipeline.reconstruction.streetview.subprocess.run", return_value=reply
            ),
            self.assertRaisesRegex(ValueError, r"403.*\[redacted\]") as error,
        ):
            StreetView("test-key")
        self.assertNotIn("test-key", str(error.exception))
        info = {
            "imageWidth": 13312,
            "imageHeight": 6656,
            "tileWidth": 512,
            "tileHeight": 512,
        }
        self.assertEqual(tile_grid(info, 3), (3328, 1664, 7, 4))

    def test_capture_keeps_only_google_attributed_panoramas(self):
        metadata = {
            "imageWidth": 2048,
            "imageHeight": 1024,
            "tileWidth": 512,
            "tileHeight": 512,
        }
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "stations.json"
            config.write_text(json.dumps([{"name": "station", "lat": 1, "lng": 2}]))
            output = Path(directory) / "capture"
            args = [
                "streetview",
                str(config),
                str(output),
                "--capture",
                "--max-panoramas",
                "1",
            ]
            module = "pipeline.reconstruction.streetview"
            with (
                patch("sys.argv", args),
                patch(f"{module}.credential"),
                patch(f"{module}.StreetView") as api,
                patch(f"{module}.load_panorama") as load,
                patch(f"{module}.perspective_views", return_value=[]),
            ):
                api.return_value.survey.return_value = {
                    "contributor": {"stations": ["station"], "metadata": metadata},
                    "google": {
                        "stations": ["station"],
                        "metadata": {**metadata, "copyright": GOOGLE_ATTRIBUTION},
                    },
                }
                load.return_value.size = (512, 256)
                main()
                self.assertEqual(load.call_args.args[1], "google")
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertNotIn("images", manifest["panoramas"][0])
            self.assertEqual(manifest["panoramas"][1]["panorama_size"], [512, 256])
