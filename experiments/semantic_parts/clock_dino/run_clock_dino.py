"""Run a frozen text-prompted part detector against an image directory."""

import argparse
import inspect
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


PROMPTS = {
    "dial_only": "clock face.",
    "tower_parts": "clock face. tower roof. lantern stage. tower shaft. tower base.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Request a single Slurm CUDA GPU for this benchmark")
    torch.set_num_threads(4)
    started = perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.model, local_files_only=True
    ).eval().to("cuda")
    postprocess = processor.post_process_grounded_object_detection
    threshold_name = "threshold" if "threshold" in inspect.signature(
        postprocess
    ).parameters else "box_threshold"
    records = []
    for path in sorted(args.images.glob("*.jpg")):
        with Image.open(path) as source:
            image = source.convert("RGB")
        width, height = image.size
        print(path.name, width, height, flush=True)
        for arm, prompt in PROMPTS.items():
            processed = processor(images=image, text=prompt, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                result = postprocess(
                    model(**processed),
                    processed.input_ids,
                    target_sizes=[(height, width)],
                    text_threshold=0.20,
                    **{threshold_name: 0.15},
                )[0]
            labels = result["text_labels"] if "text_labels" in result else result["labels"]
            detections = [
                {"label": label, "score": round(score, 6),
                 "box": [round(coord, 2) for coord in box]}
                for label, score, box in zip(
                    labels, result["scores"].tolist(), result["boxes"].tolist(), strict=True
                )
            ]
            records.append({
                "image": path.stem, "size": [width, height],
                "arm": arm, "detections": detections,
            })
    if not records:
        raise RuntimeError(f"No JPEG images in {args.images}")
    properties = torch.cuda.get_device_properties(0)
    run = {
        "model_revision": args.model.name,
        "pytorch": torch.__version__,
        "gpu": properties.name,
        "gpu_total_bytes": properties.total_memory,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": round(perf_counter() - started, 2),
        "prompts": PROMPTS,
        "min_box_score_saved": 0.15,
        "text_threshold": 0.20,
        "images": records,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(run, indent=2) + "\n")
    temporary.replace(args.output)
    print({key: value for key, value in run.items() if key != "images"}, flush=True)


if __name__ == "__main__":
    main()
