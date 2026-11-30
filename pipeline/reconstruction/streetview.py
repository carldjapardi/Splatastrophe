"""Survey or capture Street View panoramas under the project's reuse grant."""

import argparse
import io
import json
import math
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from urllib.parse import urlencode

HOST = "https://tile.googleapis.com/v1/"
DEFAULT_KEY = Path.home() / ".config" / "splatastrophe" / "maps-api-key"
GOOGLE_ATTRIBUTION = "From the Owner, Photo by: Google"


def google_authored(credit):
    """Match only the two observed formats for Google's own panoramas."""
    return credit == GOOGLE_ATTRIBUTION or bool(
        re.fullmatch(r"©\s*(?:[0-9]{4}\s+)?Google", credit or "")
    )


def credential(key_file):
    key = os.environ.get("GOOGLE_MAPS_API_KEY", "") if key_file is None else ""
    path = key_file or DEFAULT_KEY
    if not key and path.is_file():
        key = path.read_text().strip()
    if not key or any(character.isspace() for character in key):
        raise ValueError(
            f"Supply a Google Maps API key in {path} or the process environment."
        )
    return key


class StreetView:
    def __init__(self, key):
        self.key = key
        self.session = self.request(
            "createSession",
            body={"mapType": "streetview", "language": "en-US", "region": "US"},
        )["session"]

    def request(self, endpoint, params=None, body=None, *, binary=False):
        query = {"key": self.key, **(params or {})}
        if endpoint != "createSession":
            query["session"] = self.session
        url = HOST + endpoint + "?" + urlencode(query)
        # Read the URL on stdin so credentials never appear in curl's process arguments.
        config = "url = " + json.dumps(url) + "\n"
        if body is not None:
            config += 'header = "Content-Type: application/json"\n'
            config += "data = " + json.dumps(json.dumps(body)) + "\n"
        response = subprocess.run(
            [
                "curl",
                "-q",
                "--proto",
                "=https",
                "--silent",
                "--show-error",
                "--max-time",
                "35",
                "--config",
                "-",
                "--write-out",
                "\n%{http_code}",
            ],
            input=config.encode(),
            capture_output=True,
            check=False,
        )
        if response.returncode:
            raise ValueError(
                f"Street View connection failed at {endpoint} (curl {response.returncode})."
            )
        payload, _, status = response.stdout.rpartition(b"\n")
        if not status.startswith(b"2"):
            try:
                error = json.loads(payload).get("error", {})
                message = error.get("message", "").replace(self.key, "[redacted]")
                if endpoint != "createSession":
                    message = message.replace(self.session, "[redacted]")
            except (ValueError, AttributeError):
                message = ""
            raise ValueError(f"{endpoint} returned HTTP {status.decode()}. {message}")
        return payload if binary else json.loads(payload)

    def survey(self, stations, radius):
        coordinates = [
            {"lat": station["lat"], "lng": station["lng"]} for station in stations
        ]
        result = self.request(
            "streetview/panoIds", body={"locations": coordinates, "radius": radius}
        )
        ids = result["panoIds"]
        if len(ids) != len(stations):
            raise ValueError(
                "Street View returned a different number of panorama IDs than requested."
            )
        records = {}
        for station, pano in zip(stations, ids):
            if pano and pano not in records:
                info = self.request("streetview/metadata", {"panoId": pano})
                records[pano] = {"stations": [], "metadata": info}
            if pano:
                records[pano]["stations"].append(station["name"])
        return records


def tile_grid(info, zoom):
    scale = 2 ** (5 - zoom)
    width = math.ceil(info["imageWidth"] / scale)
    height = math.ceil(info["imageHeight"] / scale)
    tile_width, tile_height = info["tileWidth"], info["tileHeight"]
    return width, height, math.ceil(width / tile_width), math.ceil(height / tile_height)


def load_panorama(api, pano, info, zoom):
    from PIL import Image

    width, height, columns, rows = tile_grid(info, zoom)
    width_tile, height_tile = info["tileWidth"], info["tileHeight"]
    panorama = Image.new("RGB", (width, height))

    def fetch_tile(position):
        x, y = position
        blob = api.request(
            f"streetview/tiles/{zoom}/{x}/{y}", {"panoId": pano}, binary=True
        )
        with Image.open(io.BytesIO(blob)) as image:
            return x, y, image.convert("RGB")

    with ThreadPoolExecutor(max_workers=6) as workers:
        for x, y, image in workers.map(
            fetch_tile, product(range(columns), range(rows))
        ):
            panorama.paste(image, (x * width_tile, y * height_tile))
    return panorama


def perspective_views(panorama, destination, stem, size, fov):
    """Resample a panorama into ordinary pinhole views for feature matching."""
    import cv2
    import numpy as np

    image = np.asarray(panorama)
    image_height, image_width = image.shape[:2]
    focal = size / (2 * math.tan(math.radians(fov) / 2))
    pixels = (np.arange(size, dtype="float32") + 0.5 - size / 2) / focal
    ray_x, ray_y = np.meshgrid(pixels, -pixels)
    files = []
    for yaw, pitch in product(range(0, 360, 60), (0, 40)):
        angle = math.radians(pitch)
        raised = ray_y * math.cos(angle) + math.sin(angle)
        forward = math.cos(angle) - ray_y * math.sin(angle)
        yaw_angles = math.radians(yaw) + np.arctan2(ray_x, forward)
        elevation = np.arctan2(raised, np.hypot(ray_x, forward))
        u = ((yaw_angles / (2 * math.pi) + 0.5) * image_width - 0.5) % image_width
        v = np.clip(
            (0.5 - elevation / math.pi) * image_height - 0.5, 0, image_height - 1
        )
        photo = cv2.remap(
            image,
            u.astype("float32"),
            v.astype("float32"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        name = f"{stem}_{yaw:03}_{pitch:02}.jpg"
        if not cv2.imwrite(
            str(destination / name), photo[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise ValueError(f"Could not write {name}.")
        files.append(
            {
                "file": name,
                "panorama_yaw": yaw,
                "panorama_pitch": pitch,
                "horizontal_fov": fov,
            }
        )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stations", type=Path, help="JSON array of named latitude/longitude positions"
    )
    parser.add_argument("output", type=Path, help="Local output directory")
    parser.add_argument("--key-file", type=Path, help="Read the key from this file")
    parser.add_argument(
        "--radius", type=int, default=12, choices=range(1, 51), metavar="1-50"
    )
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Download Google-authored images after surveying",
    )
    parser.add_argument(
        "--max-panoramas", type=int, default=4, choices=range(1, 31), metavar="1-30"
    )
    parser.add_argument("--zoom", type=int, default=3, choices=range(2, 6))
    parser.add_argument(
        "--max-tiles",
        type=int,
        default=128,
        help="Abort if capture would exceed this request count",
    )
    args = parser.parse_args()
    try:
        stations = json.loads(args.stations.read_text())
        if not isinstance(stations, list) or not 1 <= len(stations) <= 100:
            raise ValueError("Supply a JSON array of 1–100 named locations.")
        if any(
            not -90 <= s["lat"] <= 90 or not -180 <= s["lng"] <= 180 for s in stations
        ):
            raise ValueError("A station is outside valid geographic coordinates.")
        if (args.output / "manifest.json").exists():
            raise ValueError(
                "Choose a new output directory so previous captures stay intact."
            )
        api = StreetView(credential(args.key_file))
        survey = api.survey(stations, args.radius)
        print(f"{len(survey)} distinct panoramas for {len(stations)} search stations.")
        records = []
        selected = {
            pano: row
            for pano, row in survey.items()
            if google_authored(row["metadata"].get("copyright"))
        }
        capture_ids = list(selected)[: args.max_panoramas] if args.capture else []
        if args.capture:
            if not capture_ids:
                raise ValueError(
                    "No Google-authored panoramas are available at these stations."
                )
            requests = sum(
                math.prod(tile_grid(selected[pano]["metadata"], args.zoom)[2:])
                for pano in capture_ids
            )
            if requests > args.max_tiles:
                raise ValueError(
                    f"Capture would request {requests} tiles, exceeding --max-tiles."
                )
        args.output.mkdir(parents=True, exist_ok=True)
        if args.capture:
            (args.output / "images").mkdir(exist_ok=True)
        for index, (pano, entry) in enumerate(survey.items()):
            info = entry["metadata"]
            record = {"name": f"pano_{index:03}", "stations": entry["stations"]}
            record["camera"] = {
                key: info[key]
                for key in (
                    "lat",
                    "lng",
                    "date",
                    "heading",
                    "tilt",
                    "roll",
                    "imageHeight",
                    "imageWidth",
                    "copyright",
                )
                if key in info
            }
            if pano in capture_ids:
                panorama = load_panorama(api, pano, info, args.zoom)
                panorama.save(args.output / f"{record['name']}.jpg", quality=96)
                record["tile_zoom"] = args.zoom
                record["panorama_size"] = list(panorama.size)
                record["images"] = perspective_views(
                    panorama, args.output / "images", record["name"], 1024, 86
                )
            records.append(record)
        manifest = {
            "source": "Google Map Tiles API / Street View",
            "radius_m": args.radius,
            "requested_stations": stations,
            "panoramas": records,
        }
        (args.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        print(f"Wrote {args.output / 'manifest.json'}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
