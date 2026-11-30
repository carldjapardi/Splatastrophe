from geo import *
from scipy.ndimage import distance_transform_edt
from PIL import Image

m = 3
# Four detected points configure heldout station: separate mast tops and hull end test the extrapolation.
obs = np.array(
    [
        [113, 239],
        [265, 237],
        [360, 228],
        [133, 18],
        [np.nan, np.nan],
        [353, 60],
        [471, 226],
    ],
    float,
)
inds = [0, 1, 2, 3]
test = [5, 6]


def pose(v):
    return Rotation.from_rotvec(v[:3]).as_matrix() @ Rinit[m], geo[m] + v[3:]


def residual(v):
    r, c = pose(v)
    return np.r_[
        ((project(P[inds], r, c) / sz - obs[inds]) / 2).flatten(),
        v[:3] / 0.1,
        v[3:] / 1.8,
    ]


adj = least_squares(residual, np.zeros(6), loss="soft_l1").x
r, c = pose(adj)
est = project(P, r, c) / sz
err = np.linalg.norm(est - obs, axis=1)
d = np.load("surface-world.npz")
v = np.r_[d["h"], d["r"]]
col = np.r_[d["hrgb"], d["rrgb"]].astype("uint8")
q = (v - c) @ r.T
xy = np.rint(project(v, r, c)).astype(int)
vis = (
    (q[:, 2] > 0)
    & (xy[:, 0] >= 0)
    & (xy[:, 0] < 1280)
    & (xy[:, 1] >= 0)
    & (xy[:, 1] < 900)
)
ii = np.flatnonzero(vis)
order = ii[np.argsort(q[ii, 2])[::-1]]
idx = np.full((900, 1280), -1)
idx[xy[order, 1], xy[order, 0]] = order
dis, nn = distance_transform_edt(idx < 0, return_indices=True)
k = idx[nn[0], nn[1]]
im = cv2.imread("images/3.jpg")[:, :, ::-1]
render = col[k].copy()
render[dis > 2] = [15, 22, 32]
qa = dis < 1.5
dev = np.mean(np.abs(col[k][qa].astype(float) - im[qa]))
sheet = Image.new("RGB", (1080, 380))
sheet.paste(Image.fromarray(im).resize((540, 380)), (0, 0))
sheet.paste(Image.fromarray(render).resize((540, 380)), (540, 0))
sheet.save("surface-heldout.jpg")
Path("surface-validation.json").write_text(
    json.dumps(
        dict(
            heldout_station=3,
            source_stations=ids,
            source_landmark_observations=sum(map(len, marks.values())),
            adjusted_poses_fit_indexes=inds,
            independent_anchor_errors_px_1280=(err[test] * sz).tolist(),
            covered_photo_pixels=int(qa.sum()),
            rgb_mae_on_covered_pixels=float(dev),
            upper_hull_samples=len(d["h"]),
            rig_samples=len(d["r"]),
        ),
        indent=2,
    )
)
