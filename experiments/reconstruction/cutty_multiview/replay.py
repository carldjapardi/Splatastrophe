"""Rebuild the Cutty Sark SOG from the archived cameras and external source files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import zipfile
import subprocess
import sys
import tarfile


def restore_pack_time(path, timestamp):
    """Normalize the DOS timestamps that splat-transform takes from the wall clock."""
    year, month, day, hour, minute, second = timestamp
    stamp = struct.pack("<HH", hour * 2048 + minute * 32 + second // 2,
                        (year - 1980) * 512 + month * 32 + day)
    content = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as archive:
        central = archive.start_dir
        for member in archive.infolist():
            local = member.header_offset
            if content[local:local+4] != b"PK\x03\x04" or content[central:central+4] != b"PK\x01\x02":
                raise ValueError("Unexpected SOG ZIP layout")
            content[local+10:local+14] = stamp
            content[central+12:central+16] = stamp
            lengths = struct.unpack_from("<HHH", content, central+28)
            central += 46 + sum(lengths)
    path.write_bytes(content)


def replay(args):
    recipe = Path(__file__).resolve().parent
    target = args.work.resolve()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(recipe / "calibrated-replay.tgz") as package:
        package.extractall(target, filter="data")
    photos = target / "photos"
    if not photos.exists():
        photos.symlink_to(args.photos.resolve(), target_is_directory=True)
    paths = {
        "CUTTY_GOOGLE": str(args.google.resolve()),
        "CUTTY_HULL": str(args.hull.resolve()),
        "OPENBLAS_NUM_THREADS": "1",
    }
    env = dict(os.environ, **paths)
    for stage in [
        "exterior_color.py",
        "deck.py",
        "refinements.py",
        "standing.py",
        "upper_rig.py",
        "fine_rig.py",
        "release_fuse.py",
    ]:
        subprocess.run([sys.executable, str(target / stage)], cwd=target, env=env, check=True)
    command = shutil.which(args.transform) or args.transform
    output = target / "cutty-sark-measured.sog"
    subprocess.run(
        [command, "-w", "--gpu", "cpu", "--sog-version", "2", str(target / "released.ply"), str(output)],
        check=True,
    )
    record = json.loads((recipe / "record.json").read_text())
    restore_pack_time(output, record["zip_timestamp"])
    expected = record["sha256"]
    obtained = hashlib.sha256(output.read_bytes()).hexdigest()
    if obtained != expected:
        raise ValueError(f"Replay produced SHA-256 {obtained}, expected {expected}")
    print(output, obtained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["photos", "google", "hull", "work"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--transform", default="splat-transform")
    replay(parser.parse_args())
