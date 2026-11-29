"""Rebuild the independent Wikimedia exterior alignment from the frozen image list."""

import argparse
import concurrent.futures
import hashlib
import io
import itertools
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import pycolmap
from PIL import Image, ImageOps


def register(scene, cache):
    entries = json.loads(
        Path(__file__).with_name("exterior-photo-training.json").read_text()
    )[scene]
    path = cache / scene
    images = path / "images"
    images.mkdir(parents=True, exist_ok=True)

    def prepare(entry):
        target = images / entry["name"]
        if not target.exists():
            request = urllib.request.Request(
                entry["url"],
                headers={
                    "User-Agent": "Splatastrophe academic photogrammetry (github.com/carldjapardi/Splatastrophe)"
                },
            )
            with urllib.request.urlopen(request, timeout=40) as response:
                photo = ImageOps.exif_transpose(
                    Image.open(io.BytesIO(response.read()))
                ).convert("RGB")
            photo.thumbnail((1550, 1550))
            photo.save(target, quality=93, subsampling=0)
        with target.open("rb") as stream:
            if hashlib.sha256(stream.read()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Source or image encoder differs for {target}")

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(prepare, entries))
    groups = defaultdict(list)
    for item in entries:
        groups[item["category"]].append(item["name"])
    names = [s for row in itertools.zip_longest(*groups.values()) for s in row if s][
        :64
    ]
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = 2
    extraction.max_image_size = 1200
    extraction.sift.max_num_features = 3100
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 2
    pairing = pycolmap.ExhaustivePairingOptions()
    pairing.block_size = 12
    database = path / "photo-sfm.db"
    pycolmap.extract_features(
        database,
        images,
        names,
        pycolmap.CameraMode.PER_IMAGE,
        extraction_options=extraction,
        device=pycolmap.Device.cpu,
    )
    pycolmap.match_exhaustive(
        database,
        matching_options=matching,
        pairing_options=pairing,
        device=pycolmap.Device.cpu,
    )
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = 2
    opts.min_model_size = 3
    opts.mapper.init_min_num_inliers = 60
    opts.random_seed = 432
    opts.ba_global_max_refinements = 2
    output = path / "sfm"
    output.mkdir(exist_ok=True)
    models = pycolmap.incremental_mapping(database, images, output, options=opts)
    return [(m.num_reg_images(), m.num_points3D()) for m in models.values()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene",
        choices=["bridge", "eiffel", "sather", "reich", "temple", "palace", "poli"],
    )
    parser.add_argument("cache", type=Path)
    print(register(**vars(parser.parse_args())))
