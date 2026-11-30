from romegeom import *

K = np.array(
    [
        [700 / np.tan(np.deg2rad(47.5)), 0, 700],
        [0, 700 / np.tan(np.deg2rad(47.5)), 640],
        [0, 0, 1],
    ]
)
R0 = {}
C0 = {}
for j, (eye_x, eye_y, angle) in enumerate(cam):
    dr = physdirection(np.array([np.sin(angle), np.cos(angle)]))
    dr /= np.linalg.norm(dr)
    eye = np.array([eye_x, eye_y, 0.113])
    fwd = np.r_[dr, np.tan(np.deg2rad(16))]
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    R0[j] = R
    C0[j] = eye


def render(j, R, eye):
    q = (v - eye) @ R.T
    z = q[:, 2]
    pix = np.rint(
        q[:, :2] / np.maximum(z[:, None], 1e-5) * K[0, 0] / 2 + [350, 320]
    ).astype(int)
    ok = (
        (z > 0.002)
        & (pix[:, 0] >= 0)
        & (pix[:, 0] < 700)
        & (pix[:, 1] >= 0)
        & (pix[:, 1] < 640)
    )
    ids = np.flatnonzero(ok)
    order = ids[np.argsort(z[ids])[::-1]]
    idx = np.full((640, 700), -1, int)
    idx[pix[order, 1], pix[order, 0]] = order
    df, nn = distance_transform_edt(idx < 0, return_indices=True)
    idx = idx[nn[0], nn[1]]
    idx[df > 3] = -1
    img = c[idx].copy()
    img[idx < 0] = 0
    return img, idx


if __name__ == "__main__":
    from PIL import Image

    sheet = Image.new("RGB", (4 * 282, 2 * 258))
    for j in range(4):
        source = Image.open(f"rome-photos/{j}.jpg")
        source.thumbnail((280, 256))
        sheet.paste(source, (282 * j, 0))
        img, idx = render(j, R0[j], C0[j])
        np.save(f"rome-initial{j}.npy", idx)
        Image.fromarray(img).save(f"rome-r{j}.jpg")
        img = Image.fromarray(img).resize((280, 256))
        sheet.paste(img, (282 * j, 258))
    sheet.save("rome-fit.jpg")
