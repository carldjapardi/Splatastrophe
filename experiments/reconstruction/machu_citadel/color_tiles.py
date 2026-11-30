import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, math

d = Path(os.environ.get("MACHU_WORKSPACE", "/tmp/trevi-stitch/machu"))
n = 2**14
x = int((-72.5458 + 180) / 360 * n)
y = int((1 - math.asinh(math.tan(math.radians(-13.1600))) / math.pi) / 2 * n)


def save(q):
    a, b = q
    p = d / f"s2-14-{a}-{b}.jpg"
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/14/{b}/{a}.jpg",
            "-o",
            str(p),
        ],
        check=True,
    )


with ThreadPoolExecutor(3) as pool:
    list(
        pool.map(
            save, [(a, b) for a in range(x - 1, x + 2) for b in range(y - 1, y + 2)]
        )
    )
