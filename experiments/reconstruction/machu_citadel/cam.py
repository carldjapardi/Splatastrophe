import os
import numpy as np, cv2, json
from pathlib import Path
from PIL import Image

d = Path(os.environ.get("MACHU_WORKSPACE", "/tmp/trevi-stitch/machu"))


def basis(az, pitch):
    a, p = np.deg2rad([az, pitch])
    return np.array(
        [
            [np.cos(a), -np.sin(a), 0],
            [-np.sin(a) * np.sin(p), -np.cos(a) * np.sin(p), np.cos(p)],
            [np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), np.sin(p)],
        ]
    )


def project(p, cam):
    b = basis(cam["az"], cam["pitch"])
    q = (p - cam["eye"]) @ b.T
    return np.c_[
        cam["cx"] + cam["f"] * q[:, 0] / q[:, 2],
        cam["cy"] - cam["f"] * q[:, 1] / q[:, 2],
    ], q[:, 2]
