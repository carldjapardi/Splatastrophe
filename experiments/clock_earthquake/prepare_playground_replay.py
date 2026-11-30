"""Package a verified Clock Tower web export with the inverse catalog alignment."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def package(source: Path, alignment: Path, output: Path) -> None:
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["version"] != 1:
        raise ValueError("Unsupported replay format")
    scenario = next((case for case in manifest["cases"] if case["id"] == "overload"), None)
    if scenario is None:
        raise ValueError("Verified export has no overload case")
    scenario["title"] = "3.2 g (magnitude unassigned)"
    manifest["cases"] = [scenario]
    with np.load(alignment) as mesh:
        manifest["alignment"] = {
            "originInMeters": mesh["center_m"].tolist(),
            "yawRadians": float(mesh["yaw_rad"]),
            "heightMeters": 45,
        }
    output.mkdir(parents=True, exist_ok=True)
    for asset in (*manifest["assets"].values(), *manifest["cases"]):
        raw = (source / asset["file"]).read_bytes()
        if "motionSHA256" in asset and hashlib.sha256(raw).hexdigest() != asset["motionSHA256"]:
            raise ValueError(f"Motion payload differs from the verified export: {asset['file']}")
        packed = gzip.compress(raw, compresslevel=9, mtime=0)
        asset["file"] = f"{Path(asset['file']).stem}-{hashlib.sha256(packed).hexdigest()[:12]}.bin.gz"
        (output / asset["file"]).write_bytes(packed)
    shutil.copyfile(source / "ATTRIBUTION.txt", output / "ATTRIBUTION.txt")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.source, args.alignment, args.output)
