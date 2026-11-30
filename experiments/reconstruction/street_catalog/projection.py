import numpy as np


def orientation(heading, pitch):
    h, p = np.deg2rad([heading, pitch])
    return np.array(
        [
            [np.cos(h), np.sin(h) * np.sin(p), np.sin(h) * np.cos(p)],
            [-np.sin(h), np.cos(h) * np.sin(p), np.cos(h) * np.cos(p)],
            [0, -np.cos(p), np.sin(p)],
        ]
    )


def project(xyz, c, latlon, zeye=6, offset=None):
    m = c["camera"]
    lat, lon = latlon
    pos = np.array(
        [
            (m["lng"] - lon) * 111200 * np.cos(np.deg2rad(lat)),
            (m["lat"] - lat) * 111200,
            zeye,
        ]
    )
    q = (xyz - pos) @ orientation(c["heading"], c["pitch"])
    uv = q[:, :2] * c["focal"] / np.maximum(q[:, 2:], 0.01) + 383.5
    if offset is not None:
        uv = uv @ offset[:, :2].T + offset[:, 2]
    return uv, q[:, 2]
