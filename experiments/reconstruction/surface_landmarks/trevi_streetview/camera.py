"""Project surveyed Via Poli coordinates into equirectangular images."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def pixels(world, cam):
    rr = Rotation.from_rotvec([cam[1], cam[2], 0]).inv().apply(world - cam[3:6])
    return np.stack(
        [
            cam[0] + 600 / np.pi * np.arctan2(-rr[:, 0], -rr[:, 1]),
            300 - 600 / np.pi * np.arctan2(rr[:, 2], np.linalg.norm(rr[:, :2], axis=1)),
        ],
        axis=1,
    )


def grid(w, h):
    x, z = np.meshgrid(np.linspace(26.75, 0.05, w), np.linspace(21.38, 0.10, h))
    return np.c_[x.ravel(), np.zeros(x.size), z.ravel()]


def sample(im, cam, g, size):
    h, w = size
    ij = pixels(g, cam).reshape((h, w, 2))
    ij[:, :, 0] %= 1200
    return cv2.remap(
        im,
        (ij[:, :, 0] * im.shape[1] / 1200).astype("f"),
        (ij[:, :, 1] * im.shape[0] / 600).astype("f"),
        cv2.INTER_LINEAR,
    )


def toworld(p, w, h):
    return np.stack(
        [
            26.75 - p[:, 0] * 26.7 / (w - 1),
            np.zeros(len(p)),
            21.38 - p[:, 1] * 21.28 / (h - 1),
        ],
        1,
    )
