import json, numpy as np
from scipy.optimize import least_squares

cams = {
    int(k): {k: np.array(v) for k, v in a.items()}
    for k, a in json.load(open("cameras.json")).items()
}
sz = 1280 / 540


def proj(p, j):
    a = cams[j]
    q = p @ a["R"].T + a["t"]
    return q[..., :2] / q[..., 2:] * a["f"] + [640, 450]


bases = {
    0: [[215, 247], [268, 227], [331, 208]],
    1: [[210, 198], [276, 187], [385, 171]],
    2: [[120, 263], [271, 239], [394, 208]],
    4: [[101, 214], [245, 206], [333, 193]],
    5: [[148, 237], [270, 259], [348, 277]],
}


def fit_landmark(ix):
    fun = lambda x: np.concatenate(
        [proj(x, j) - np.array(rows[ix]) * sz for j, rows in bases.items()]
    )
    res = least_squares(
        fun, np.median(np.load("xyz.npy"), axis=0), loss="soft_l1", f_scale=3
    )
    return res.x


b = np.array([fit_landmark(i) for i in range(3)])
a0 = b[1]
axis = b[2] - b[0]
sep = np.linalg.norm(axis)
axis /= sep
up = np.mean([-c["R"][1] for c in cams.values()], axis=0)
up -= axis * (up @ axis)
up /= np.linalg.norm(up)
side = np.cross(axis, up)
side /= np.linalg.norm(side)
# Fit upright from median directions between a traced mast base and a visible point directly above.
vec = []
tips = {
    0: [[209, 107], [249, 48], [304, 29]],
    1: [[211, 37], [280, 3], [385, 6]],
    2: [[127, 40], [239, 7], [350, 33]],
    4: [[94, 5], [230, 8], [320, 48]],
    5: [[197, 20], [299, 67], [359, 143]],
}
for j, c in cams.items():
    for k in range(3):
        pix = np.array([bases[j][k], tips[j][k]]) * sz
        rays = np.c_[(pix - [640, 450]) / c["f"], np.ones(2)] @ c["R"]
        norm = np.cross(*rays)
        vec.append(norm / np.linalg.norm(norm))
u, s, v = np.linalg.svd(vec)
up = v[-1]
up *= np.sign(up @ (-np.mean([c["R"][1] for c in cams.values()], axis=0)))
axis -= up * (up @ axis)
axis /= np.linalg.norm(axis)
side = np.cross(up, axis)
if __name__ == "__main__":
    print("bases", b, "span", sep)
    for j in cams:
        print(j, "residual/540", np.round(proj(b, j) / sz - bases[j], 1))
