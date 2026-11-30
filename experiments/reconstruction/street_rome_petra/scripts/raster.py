import cv2, numpy as np
from plyfile import PlyData
from scipy.ndimage import distance_transform_edt


def read(fn):
    p = PlyData.read(fn)["vertex"].data
    v = np.stack([p[k] for k in "xyz"], 1)
    c = np.uint8(
        np.clip(
            np.stack([p[f"f_dc_{k}"] for k in range(3)], 1) * 0.28209479 + 0.5, 0, 1
        )
        * 255
    )
    return v, c


def project(v, c, eye, target, f=660, w=760, h=680, up=np.array([0, 0, 1.0])):
    fwd = np.subtract(target, eye)
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.vstack([right, -up, fwd])
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    q = (v - eye) @ R.T
    z = q[:, 2]
    uv = q[:, :2] / np.maximum(z[:, None], 1e-9) * f + [w / 2, h / 2]
    pix = uv.round().astype(np.int32)
    good = (
        (z > 0)
        & (pix[:, 0] >= 0)
        & (pix[:, 0] < w)
        & (pix[:, 1] >= 0)
        & (pix[:, 1] < h)
    )
    ids = np.flatnonzero(good)
    order = ids[np.argsort(z[ids])[::-1]]
    index = np.full((h, w), -1, int)
    index[pix[order, 1], pix[order, 0]] = order
    dist, nearest = distance_transform_edt(index < 0, return_indices=True)
    index = index[nearest[0], nearest[1]]
    im = c[index].copy()
    im[dist > 3] = 0
    index[dist > 3] = -1
    return im, index


if __name__ == "__main__":
    v, c = read("petra-all.ply")
    for i, (dx, dy) in enumerate([(0.88, -0.48), (-0.88, 0.48)]):
        target = [0.03, 0.0, 0.37]
        im, idx = project(
            v, c, np.array(target) + [dx * 0.88, dy * 0.88, 0.025], target
        )
        cv2.imwrite("pet-view" + str(i) + ".jpg", im[:, :, ::-1])
        np.save("pet-index" + str(i), idx)
    v, c = read("rome-all.ply")
    im, idx = project(
        v, c, [0, 0, 2], [0, 0, 0], 1900, 1000, 540, up=np.array([0, 1.0, 0])
    )
    cv2.imwrite("rome-top.jpg", im[:, :, ::-1])
    np.save("rome-top-idx", idx)
