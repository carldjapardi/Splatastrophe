"""Rasterize exact native triangle coverage at the matched PlayCanvas camera."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from compare_sampling import load_mesh


def render(source, render_path, out):
    fixture = json.loads(render_path.read_text())
    width, height = fixture["width"], fixture["height"]
    preset = fixture["preset"]
    pitch = preset["pitch"]
    target = np.asarray(preset["target"])
    triangles, _ = load_mesh(source)
    out.mkdir(exist_ok=True, parents=True)
    for name, view in fixture["views"].items():
        yaw = view["yaw"]
        distance = view["zoom"] * preset["distance"]
        outward = np.array([np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), np.sin(pitch)])
        eye = target + distance * outward
        right = np.cross([0,0,1], outward)
        right /= np.linalg.norm(right)
        up = np.cross(outward, right)
        camera = (triangles[:, :, :3] - eye) @ np.column_stack((right, up, -outward))
        z = camera[:, :, 2]
        focal = .5 * height / np.tan(np.radians(45 / 2))
        camera[:, :, 0] = .5 * width + focal * camera[:, :, 0] / z
        camera[:, :, 1] = .5 * height - focal * camera[:, :, 1] / z
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            coordinates = Path(scratch) / "screen.bin"
            depth = Path(scratch) / "depth.bin"
            camera.astype("f").tofile(coordinates)
            subprocess.run((str(Path(__file__).with_name("raster_support")), str(coordinates), str(depth), str(width), str(height)), check=True)
            values = np.fromfile(depth, dtype="f").reshape(height, width)
        np.save(out / f"{name}-depth.npy", values)
        Image.fromarray(np.isfinite(values).astype("uint8") * 255).save(out / f"{name}-support.png")
        print(name, np.isfinite(values).sum(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("render_path", type=Path)
    cli.add_argument("out", type=Path)
    render(**vars(cli.parse_args()))
