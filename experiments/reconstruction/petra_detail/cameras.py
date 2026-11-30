"""Resect a separate Street View photograph on the textured Treasury survey."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

# Front orthographic survey pixels (720 square) and corresponding landmarks in
# the independent 700 x 640 plaza image: eave, pediments, tholos, column capitals.
CONTROL = np.array(
    [
        [139, 125, 255, 320],
        [548, 102, 461, 257],
        [158, 237, 264, 380],
        [527, 231, 447, 347],
        [343, 135, 356, 325],
        [286, 248, 327, 373],
        [401, 248, 388, 365],
        [342, 413, 349, 464],
        [168, 449, 268, 486],
        [518, 446, 459, 487],
        [509, 407, 447, 456],
        [172, 407, 271, 462],
        [187, 491, 280, 508],
        [250, 491, 308, 510],
        [306, 491, 335, 513],
        [389, 491, 376, 513],
        [441, 490, 409, 515],
        [501, 489, 449, 516],
    ]
)
HELDOUT = [2, 5, 8, 11, 13, 16]


def prepare(d, old):
    c = json.loads((d / "coordinates.json").read_text())
    scale = c["scale"]
    center = np.array(c["center"])
    v = np.load(d / "vertex.npy", mmap_mode="r")[:, :3]
    lim = np.percentile(v[:, [0, 2]], [0.02, 99.98], axis=0)
    s = 665 / np.max(lim[1] - lim[0])
    x = np.rint(360 + (v[:, 0] - lim[:, 0].mean()) * s).astype(int)
    y = np.rint(360 - (v[:, 2] - lim[:, 1].mean()) * s).astype(int)
    okay = (x >= 0) & (x < 720) & (y >= 0) & (y < 720)
    ix = np.flatnonzero(okay)
    ix = ix[np.argsort(-v[ix, 1])]
    front = np.full((720, 720), -1, int)
    front[y[ix], x[ix]] = ix
    near = distance_transform_edt(
        front < 0, return_distances=False, return_indices=True
    )
    indices = front[near[0], near[1]]
    pts = (v[indices[CONTROL[:, 1], CONTROL[:, 0]]] - center) / scale
    validate = np.isin(np.arange(len(pts)), HELDOUT)
    actual = CONTROL[:, 2:].astype(float)
    oc = json.loads((old / "petra-photo-validation.json").read_text())
    fk = oc["f"] * 0.5
    K = np.array([[fk, 0, 350], [0, fk, 320], [0, 0, 1.0]])
    _, rv, tv = cv2.solvePnP(pts[~validate].astype("d"), actual[~validate], K, None)
    R = cv2.Rodrigues(rv)[0]
    eye = -R.T @ tv[:, 0]
    q = (pts @ R.T + tv.ravel()) @ K.T
    predicted = q[:, :2] / q[:, 2:]
    err = np.linalg.norm(predicted - actual, axis=1)
    # Previous model has its own calibrated panorama pose and unit convention.
    o = np.load(old / "petra-orientation.npz")
    ro = np.array(oc["R"])
    eo = -ro.T @ np.array(oc["t"])
    oldeye = (eo - o["center"]) @ o["basis"] / o["scale"] - o["offset"]
    oldR = ro @ o["basis"]
    (d / "camera-check.json").write_text(
        json.dumps(
            dict(
                photo=3,
                fit_count=int((~validate).sum()),
                test_indices=HELDOUT,
                test_median_error_px=float(np.median(err[validate])),
                test_max_error_px=float(err[validate].max()),
                projection=predicted.tolist(),
                resolution=[700, 640],
            ),
            indent=2,
        )
    )
    photo = cv2.resize(cv2.imread(str(old / "petra-photos/3.jpg")), (700, 640))
    cv2.imwrite(str(d / "reference.jpg"), photo)
    previous = json.loads((old / "petra-orbit/transforms.json").read_text())
    for label, r, e in [("new", R, eye), ("old", oldR, oldeye)]:
        orbit = d / (label + "-orbit")
        (orbit / "images").mkdir(parents=True, exist_ok=True)
        poses = []
        for j in range(4):
            f = previous["frames"][j].copy()
            poses.append(f)
        mat = np.eye(4)
        mat[:3, :3] = r.T @ np.diag([1, -1, -1])
        mat[:3, 3] = e
        poses.append(
            dict(
                file_path="images/eval_04.jpg",
                transform_matrix=mat.tolist(),
                w=700,
                h=640,
                fl_x=fk,
                fl_y=fk,
                cx=350,
                cy=320,
            )
        )
        poses.extend(previous["frames"][4:])
        for f in poses:
            Image.new("RGB", (f["w"], f["h"])).save(orbit / f["file_path"])
        (orbit / "transforms.json").write_text(
            json.dumps(dict(camera_model="OPENCV", frames=poses))
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("previous", type=Path)
    a = ap.parse_args()
    prepare(a.directory, a.previous)
