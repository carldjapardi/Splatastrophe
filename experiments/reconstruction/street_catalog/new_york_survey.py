from pathlib import Path
import argparse, json, io
from concurrent.futures import ThreadPoolExecutor
import numpy as np, laspy
from experiments.reconstruction.surface_landmarks.fetch_survey import download

parser = argparse.ArgumentParser(
    description="Fetch measured USGS laser returns in the two New York landmark footprints."
)
parser.add_argument("output", type=Path)
root = parser.parse_args().output
base = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/NY_NewYorkCity/"
info = json.loads(download(base + "ept.json"))
box = np.array(info["bounds"])
print(info["boundsConforming"], flush=True)
for scene, lat, lon, r in [
    ("statue-of-liberty", 40.68925, -74.04450, 60),
    ("brooklyn-bridge", 40.70608, -73.99686, 855),
]:
    center = 6378137 * np.array(
        [np.deg2rad(lon), np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2))]
    )
    scale = np.cos(np.deg2rad(lat))
    rad = r / scale

    def overlap(k):
        dep, x, y, z = map(int, k.split("-"))
        w = (box[3] - box[0]) / 2**dep
        o = box[:3] + w * np.array([x, y, z])
        low = np.r_[center - rad, -2]
        high = np.r_[center + rad, 115]
        if np.any(o > high) or np.any(o + w < low):
            return False
        if scene == "brooklyn-bridge":
            xy = (o[:2] + w / 2 - center) * scale
            if abs(xy @ [0.74, 0.673]) > 35 + w * scale * 0.72:
                return False
        return True

    def keys(k):
        for ky, n in json.loads(
            download(base + "ept-hierarchy/" + k + ".json")
        ).items():
            if overlap(ky):
                if n == -1:
                    yield from keys(ky)
                elif n:
                    yield ky

    def read(k):
        las = laspy.read(io.BytesIO(download(base + "ept-data/" + k + ".laz")))
        p = np.c_[(las.x - center[0]) * scale, (las.y - center[1]) * scale, las.z]
        keep = (np.abs(p[:, :2]).max(axis=1) < r) & (p[:, 2] > 0) & (p[:, 2] < 115)
        if scene == "brooklyn-bridge":
            keep &= abs(p[:, :2] @ [0.74, 0.673]) < 29
        return np.c_[
            p[keep],
            np.asarray(las.intensity)[keep],
            np.asarray(las.classification)[keep],
        ]

    ks = list(keys("0-0-0-0"))
    print(scene, len(ks), flush=True)
    if ks:
        with ThreadPoolExecutor(5) as pool:
            pts = np.vstack(list(pool.map(read, ks)))
        (root / scene).mkdir(parents=True, exist_ok=True)
        np.save(root / scene / "laser.npy", pts)
        print("points", len(pts), pts[:, 2].max(), flush=True)
