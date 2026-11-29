"""Correct the base colors of the Eiffel Tower and Sather Tower SOGs."""

import argparse
import copy
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read_image(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    with Image.open(io.BytesIO(archive.read(name))) as image:
        return np.array(image)


def main(source: Path, output: Path) -> None:
    scene = source.name.split("-surface")[0]
    if scene not in {"eiffel-tower", "sather-tower"}:
        raise ValueError("Expected the Eiffel Tower or Sather Tower catalog asset")
    with zipfile.ZipFile(source) as archive:
        meta = json.loads(archive.read("meta.json"))
        if meta["version"] != 2 or "shN" in meta:
            raise ValueError("Expected a SOG v2 asset with base colors only")
        count = meta["count"]
        means = [read_image(archive, name) for name in meta["means"]["files"]]
        image = read_image(archive, "sh0.webp")
    low, high = [
        channel.reshape(-1, channel.shape[-1])[:count, :3].astype(float)
        for channel in means
    ]
    lo, hi = map(np.array, (meta["means"]["mins"], meta["means"]["maxs"]))
    pos = lo + (hi - lo) * (low + high * 256) / 65535
    pos = np.sign(pos) * np.expm1(abs(pos))
    h = pos[:, 2] / pos[:, 2].max()
    ids = image.reshape(-1, 4)[:count, :3]
    table = np.array(meta["sh0"]["codebook"]) * 0.28209479177387814 + 0.5
    rgb = table[ids]
    weights = np.array([0.2126, 0.7152, 0.0722])
    lum = rgb @ weights
    if scene.startswith("sather"):
        # Blue and cyan sky contamination on the roof above the cornice.
        blue = rgb[:, 2] - np.minimum(rgb[:, 0], rgb[:, 1])
        mask = (h >= 0.825) & (rgb[:, 2] > rgb[:, 0] + 0.025) & (blue > 0.04)
        strength = np.clip((blue - 0.04) / 0.10, 0, 1)
        desired = rgb + strength[:, None] * (lum[:, None] - rgb)
    else:
        # Warm ironwork up to the antenna mast. Taper the chroma at luminance extremes.
        mask = h < 0.92
        spread = np.minimum.reduce(
            [np.full(count, 0.118), lum * 0.36, (1 - lum) * 0.52]
        )
        tint = np.array([1.0, 0.04, -0.78])
        tint -= tint @ weights
        desired = lum[:, None] + spread[:, None] * tint + 0.09 * (rgb - lum[:, None])
    thresholds = (table[:-1] + table[1:]) / 2
    ids[mask] = np.searchsorted(thresholds, desired[mask]).astype(np.uint8)
    after = table[ids]
    blob = io.BytesIO()
    Image.fromarray(image).save(
        blob, format="WEBP", lossless=True, exact=True, method=4
    )
    dst = output / (scene + ".sog")
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(dst, "w") as edited:
        for entry in archive.infolist():
            edited.writestr(
                copy.copy(entry),
                blob.getvalue()
                if entry.filename == "sh0.webp"
                else archive.read(entry),
            )
    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(dst) as edited:
        if any(
            archive.read(name) != edited.read(name)
            for name in archive.namelist()
            if name != "sh0.webp"
        ):
            raise ValueError("Noncolor data changed during export")
        if not np.array_equal(read_image(edited, "sh0.webp"), image):
            raise ValueError("Color texture did not round-trip losslessly")
    delta = abs(after @ weights - lum)
    changed = np.any(rgb != after, axis=1)
    print(
        scene,
        count,
        changed.sum(),
        np.percentile(delta[mask] * 255, [50, 95, 100]),
        flush=True,
    )
    rows = Image.new("RGB", (8 * 150, 2 * 322), (242, 240, 237))
    for idx, a in enumerate(np.arange(8) * np.pi / 4):
        axis = np.array([np.cos(a), np.sin(a)])
        u = pos[:, :2] @ axis
        d = pos[:, :2] @ np.array([-axis[1], axis[0]])
        s = 299 if scene.startswith("eiffel") else 1240
        x = np.rint(75 + u * s).astype(int)
        y = np.rint(9 + (1 - h) * s).astype(int)
        valid = (x >= 0) & (x < 150) & (y >= 0) & (y < 305)
        ix = np.flatnonzero(valid)
        ix = ix[np.argsort(d[ix], kind="stable")]
        for row, colors in enumerate([rgb, after]):
            view = np.full((306, 150, 3), [242, 240, 237], dtype="uint8")
            view[y[ix], x[ix]] = np.clip(colors[ix] * 255, 0, 255).astype("uint8")
            rows.paste(Image.fromarray(view), (idx * 150, row * 322))
            ImageDraw.Draw(rows).text(
                (idx * 150 + 4, row * 322 + 307),
                f"{['Before', 'After'][row]} {idx * 45}°",
                fill="black",
            )
    rows.save(output / (scene + "-orbit.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
