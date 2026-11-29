"""Stage verified originals for the Great Buddha Hall roof transfer."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote, unquote
from urllib.request import Request, urlopen
from PIL import Image


def retrieve(url, path, checksum):
    if not path.exists():
        req = Request(
            url,
            headers={"User-Agent": "Splatastrophe/1.0 (research photo registration)"},
        )
        blob = urlopen(req, timeout=30).read()
        if hashlib.sha256(blob).hexdigest() != checksum:
            raise ValueError(f"Upstream source changed at {url}")
        path.write_bytes(blob)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Local checksum differs at {path}")


def stage(record_path, destination):
    record = json.loads(record_path.read_text())
    destination.mkdir(parents=True, exist_ok=True)
    for entry in record["source_photography"]:
        filename = unquote(entry["source"].split("/wiki/File:")[-1])
        prefix = hashlib.md5(filename.encode()).hexdigest()
        url = f"https://upload.wikimedia.org/wikipedia/commons/{prefix[0]}/{prefix[:2]}/{quote(filename)}"
        retrieve(url, destination / entry["file"], entry["sha256"])
    mosaic = Image.new("RGB", (512, 512))
    for tile in record["overhead"]["tiles"]:
        x, y = tile["url"].split("/")[-2:]
        path = destination / f"gsi-{x}-{y}"
        retrieve(tile["url"], path, tile["sha256"])
        mosaic.paste(
            Image.open(path),
            ((int(x) - 229987) * 256, (int(y.split(".")[0]) - 104110) * 256),
        )
    mosaic.save(destination / "gsi-mosaic.jpg", quality=98)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record_path", type=Path)
    parser.add_argument("destination", type=Path)
    stage(**vars(parser.parse_args()))
