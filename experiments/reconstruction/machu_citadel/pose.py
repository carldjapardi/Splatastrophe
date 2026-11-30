from cam import *
from scipy.optimize import least_squares

W = np.array(
    [
        [-33, 902, 293],
        [-159, 272, 79],
        [-48, 39, 44],
        [-61, 186, 36],
        [-18, -15, 46],
        [53, -72, 36],
    ],
    float,
)
O = np.array([[328, 179], [153, 299], [220, 391], [273, 383], [270, 451], [430, 470]])


def camera(t):
    return dict(eye=t[:3].tolist(), az=t[3], pitch=t[4], f=t[5], cx=350, cy=341.6)


def residual(t):
    calc = project(W, camera(t))[0]
    return np.r_[(calc - O).ravel(), (t[:2] - [-70, -278]) * 0.055, (t[2] - 86) * 0.13]


fit = least_squares(
    residual,
    [-70, -278, 86, 5, -3, 800],
    bounds=([-170, -550, 55, -30, -22, 300], [130, -170, 175, 35, 16, 2200]),
    loss="soft_l1",
    f_scale=4,
)
c = camera(fit.x)
print(fit.x, project(W, c)[0].round(), np.linalg.norm(project(W, c)[0] - O, axis=1))
(d / "photo-camera.json").write_text(json.dumps(c, indent=2))
