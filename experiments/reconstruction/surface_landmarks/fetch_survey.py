"""Download the bounded laser returns or DSM used by the catalog exports."""

import argparse
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np


def download(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def fetch_lidar(scene, root):
    import laspy

    bridge = scene == "bridge"
    if bridge:
        dataset, lon, lat = "CA_SanFrancisco_1_B23", -122.47830, 37.81993
        radius, zrange = [300, 1400], [2, 255]
    else:
        dataset, lon, lat = "CA_AlamedaCo_3_2021", -122.25779, 37.87206
        radius, zrange = [19, 19], [50, 300]
    center = 6378137 * np.array(
        [math.radians(lon), math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))]
    )
    lower, upper = np.r_[center - radius, zrange[0]], np.r_[center + radius, zrange[1]]
    base = f"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{dataset}/"
    bounds = np.array(json.loads(download(base + "ept.json"))["bounds"])
    side = bounds[3] - bounds[0]

    def nodes(page):
        for key, count in json.loads(
            download(base + f"ept-hierarchy/{page}.json")
        ).items():
            depth, x, y, z = map(int, key.split("-"))
            width = side / 2**depth
            origin = bounds[:3] + width * np.array([x, y, z])
            if np.any(origin > upper) or np.any(origin + width < lower):
                continue
            if bridge:
                offset = origin[:2] + width / 2 - center
                if (
                    depth > 12
                    or abs(offset[0] + 0.121 * offset[1]) > 45 + 0.561 * width
                ):
                    continue
            if count == -1:
                yield from nodes(key)
            elif count > 0:
                yield key

    def read(key):
        las = laspy.read(io.BytesIO(download(base + f"ept-data/{key}.laz")))
        xyz = np.c_[las.x, las.y, las.z]
        keep = np.all((xyz >= lower) & (xyz <= upper), axis=1)
        if bridge:
            off = xyz[:, :2] - center
            keep &= abs(off[:, 0] + 0.121 * off[:, 1]) < 33
        return np.c_[
            xyz[keep],
            np.asarray(las.intensity)[keep],
            np.asarray(las.classification)[keep],
        ]

    with ThreadPoolExecutor(4) as pool:
        points = np.vstack(list(pool.map(read, nodes("0-0-0-0"))))
    points[:, :2] = (points[:, :2] - center) * math.cos(math.radians(lat))
    np.save(root / (dataset + ".npy"), points)


def fetch_palace(root):
    base = "https://environment.data.gov.uk/spatialdata/lidar-composite-digital-surface-model-last-return-dsm-1m/wcs?"
    params = dict(
        service="WCS",
        request="GetCoverage",
        version="2.0.1",
        coverageId="9ba4d5ac-d596-445a-9056-dae3ddec0178__Lidar_Composite_Elevation_LZ_DSM_1m",
        format="image/tiff",
        subset=["E(530100,530425)", "N(179205,179710)"],
    )
    (root / "palace-complete.tif").write_bytes(
        download(base + urlencode(params, doseq=True))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["sather", "bridge", "palace"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.scene == "palace":
        fetch_palace(args.root)
    else:
        fetch_lidar(args.scene, args.root)
