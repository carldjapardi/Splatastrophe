"""Read the RealityCapture OBJ with separate vertex and photographic UV indices."""

from pathlib import Path
import numpy as np


def load(directory):
    for name, prefix, width, dtype in [
        ("vertex", b"v ", 6, "f"),
        ("texture", b"vt ", 2, "f"),
        ("triangle", b"f ", 6, "i"),
    ]:
        cache = directory / (name + ".npy")
        if cache.exists():
            continue
        groups = []
        lines = []

        def flush():
            raw = b"".join(lines).replace(b"/", b" ")
            groups.append(np.fromstring(raw, sep=" ", dtype=dtype).reshape(-1, width))
            lines.clear()

        with (directory / "petra.obj").open("rb") as stream:
            for line in stream:
                if line.startswith(prefix):
                    lines.append(line[len(prefix) :])
                    if len(lines) == 50000:
                        flush()
        if lines:
            flush()
        arr = np.concatenate(groups)
        if name == "triangle":
            arr -= 1
        np.save(cache, arr)
    return [
        np.load(directory / (name + ".npy"), mmap_mode="r")
        for name in ["vertex", "texture", "triangle"]
    ]


if __name__ == "__main__":
    import sys

    arr = load(Path(sys.argv[1]))
    for a in arr:
        print(a.shape, a.min(axis=0), a.max(axis=0))
