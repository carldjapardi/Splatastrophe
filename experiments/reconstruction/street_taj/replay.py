"""Replay a measured color transfer from its registered, private photo inputs."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from refine import refine


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input fingerprint differs for {path}")


def replay(record, asset, acquisition, renders, output, support_renders=None):
    description = json.loads(record.read_text())
    verify(asset, description["baseline_sha256"])
    with tempfile.TemporaryDirectory() as directory:
        workspace = Path(directory)
        if "training_support" in description:
            if support_renders is None:
                raise ValueError("The Taj recipe uses the 27 recorded training renders")
            frames = []
            for i, support in enumerate(description["training_support"]):
                verify(support_renders / f"eval-gt-{i:05d}.png", support["gt_sha256"])
                verify(support_renders / f"eval-render-{i:05d}.png", support["render_sha256"])
                frames.append(support["frame"])
            (workspace / "support.json").write_text(json.dumps(frames))
        recipe = []
        for i, patch in enumerate(description["patches"]):
            photo = acquisition / patch["source"]
            baseline = renders / patch["baseline_render"]
            verify(photo, patch["source_sha256"])
            verify(baseline, patch["baseline_sha256"])
            camera = workspace / f"pose-{i}.json"
            camera.write_text(json.dumps(dict(patch["pose"], source=photo.name)))
            options = {
                key: patch[key] for key in (
                    "polygon", "strength", "color_strength", "depth_tolerance", "bounds"
                ) if key in patch
            }
            if patch.get("training_support"):
                options["support"] = [str(workspace / "support.json"), str(support_renders)]
            recipe.append(dict(options, photo=str(photo), baseline=str(baseline), camera=str(camera)))
        recipe_file = workspace / "patches.json"
        recipe_file.write_text(json.dumps(recipe))
        refine(asset, recipe_file, output)
    verify(output, description["candidate_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("record", "asset", "acquisition", "renders", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--support-renders", type=Path)
    replay(**vars(parser.parse_args()))
