import json
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from prep import D, frame
from geom import controls
from build import pano_sample

LANDMARKS = {
    "giza": (
        11,
        {"b0": [313, 335], "b3": [398, 341], "b2": [495, 329], "t": [402, 258]},
    ),
    "castillo": (
        13,
        {
            "b3": [5, 394],
            "b2": [666, 337],
            "t3": [332, 178],
            "t2": [417, 183],
            "s21": [360, 377],
            "s20": [519, 360],
            "u21": [346, 210],
            "u20": [407, 213],
        },
    ),
}


def perspective(cam, pose, shift, f):
    eye = cam["camera"] + shift
    basis = cam["rotation"] @ Rotation.from_rotvec(pose).as_matrix().T
    return eye, basis


def make(name):
    out = D / (name + "-output")
    idx, anchors = LANDMARKS[name]
    c = json.loads((D / (name + "-views") / "cameras.json").read_text())[idx]
    cs = controls(name)
    p = np.array([cs[k] for k in anchors])
    uv = np.array(list(anchors.values()))
    f = c["focal"]

    def uvfit(t):
        eye, b = perspective(c, t[:3], t[3:], f)
        q = (p - eye) @ b.T
        return np.c_[400 + f * q[:, 0] / q[:, 2], 300 - f * q[:, 1] / q[:, 2]]

    def residual(t):
        return np.r_[(uvfit(t) - uv).ravel(), t[:3] * 2, t[3:] * 0.06]

    fit = least_squares(residual, np.zeros(6), loss="soft_l1", f_scale=3, max_nfev=500)
    eye, b = perspective(c, fit.x[:3], fit.x[3:], f)
    mult = 2.65 if name == "giza" else 1.0
    yy, xx = np.indices((600, 800))
    ref = (
        pano_sample(
            c,
            np.c_[((xx.ravel() - 400) / mult + 400), ((yy.ravel() - 300) / mult + 300)],
            {},
        )
        .reshape(600, 800, 3)
        .astype("uint8")
    )
    Image.fromarray(ref).save(out / "heldout-photo.jpg", quality=94)
    camdir = out / "orbit"
    (camdir / "images").mkdir(exist_ok=True, parents=True)
    frames = []

    def push(eye, b, f, tag):
        mat = np.eye(4)
        mat[:3, :3] = np.stack([b[0], b[1], -b[2]], 1)
        mat[:3, 3] = eye
        file = "images/" + tag + ".jpg"
        Image.new("RGB", (800, 600)).save(camdir / file)
        frames.append(
            dict(
                file_path=file,
                transform_matrix=mat.tolist(),
                w=800,
                h=600,
                fl_x=f,
                fl_y=f,
                cx=400,
                cy=300,
            )
        )

    push(eye, b, f * mult, "eval0")
    target = np.array([0, 0, 44 if name == "giza" else 9.6])
    rad = 490 if name == "giza" else 112
    for i, a in enumerate([33, 123, 213, 303]):
        pitch = 13
        f2 = 880 if name == "giza" else 830
        basis = frame(a + 180, -pitch)
        push(target - basis[2] * rad, basis, f2, "eval" + str(i + 1))
    push(eye, b, f * mult, "train1")
    push(eye + np.array([2, 0, 0]), b, f * mult, "train2")
    (camdir / "transforms.json").write_text(
        json.dumps(dict(camera_model="OPENCV", frames=frames))
    )
    err = np.linalg.norm(uvfit(fit.x) - uv, axis=1)
    src = json.loads((out / "sources.json").read_text())
    src["heldout"] = dict(
        camera_id=idx,
        source=c["source"],
        registration_controls=anchors,
        alignment_median_px=float(np.median(err)),
        alignment_max_px=float(err.max()),
        reference_frame=[800, 600],
        heldout_crop_zoom=mult,
    )
    (out / "sources.json").write_text(json.dumps(src, indent=2))
    print(name, src["heldout"])


if __name__ == "__main__":
    for n in ["giza", "castillo"]:
        make(n)
