"""Survey the exterior of one landmark and capture distinct Google camera positions."""

import argparse
import csv
import json
import math
from pathlib import Path

from pipeline.reconstruction.streetview import (
    StreetView,
    credential,
    google_authored,
    load_panorama,
)

SITES = Path(__file__).with_name("stations.csv")


def stations(site):
    lat, lng = float(site["lat"]), float(site["lng"])
    yield {"name": "center", "lat": lat, "lng": lng}
    for radius in (int(site["r1"]), int(site["r2"])):
        for angle in range(0, 360, 30):
            bearing = math.radians(angle)
            yield {
                "name": f"{radius}m-{angle}",
                "lat": lat + radius * math.cos(bearing) / 111200,
                "lng": lng
                + radius * math.sin(bearing) / (111200 * math.cos(math.radians(lat))),
            }


def main():
    with SITES.open() as source:
        sites = {row["id"]: row for row in csv.DictReader(source)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=sorted(sites))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Download one panorama per occupied 45-degree sector",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    site = sites[args.site]
    api = StreetView(credential(None))
    cameras = api.survey(list(stations(site)), 30)
    candidates = {}
    for pano, match in cameras.items():
        camera = match["metadata"]
        if not google_authored(camera.get("copyright")):
            continue
        lat, lng = float(site["lat"]), float(site["lng"])
        east = (lng - camera["lng"]) * 111200 * math.cos(math.radians(lat))
        north = (lat - camera["lat"]) * 111200
        bearing = math.degrees(math.atan2(east, north)) % 360
        sector = int(((bearing + 22.5) % 360) // 45)
        score = abs(math.hypot(east, north) - int(site["r2"]))
        if sector not in candidates or score < candidates[sector][0]:
            candidates[sector] = score, pano, camera
    selected = []
    for index, (_, pano, camera) in enumerate(
        value for _, value in sorted(candidates.items())
    ):
        record = {
            k: camera.get(k)
            for k in ("lat", "lng", "heading", "tilt", "roll", "date", "copyright")
        }
        if args.capture:
            name = f"panorama-{index:02d}.jpg"
            load_panorama(api, pano, camera, 3).save(args.output / name, quality=96)
            record["file"] = name
        selected.append(record)
    manifest = {"site": site, "distinct_matches": len(cameras), "selected": selected}
    (args.output / "survey.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
