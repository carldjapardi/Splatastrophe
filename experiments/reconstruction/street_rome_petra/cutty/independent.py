from geo import *
from scipy.ndimage import distance_transform_edt
from PIL import Image
import sys

tag = sys.argv[1] if len(sys.argv) > 1 else "final"
d = np.load(tag + "-world.npz")
v = np.r_[d["h"][::2], d["r"][::2]]
color = np.r_[d["hrgb"][::2], d["rrgb"][::2]].astype("uint8")


def renderidx(r, c):
    q = (v - c) @ r.T
    xy = np.rint(project(v, r, c)).astype(int)
    ok = (
        (q[:, 2] > 0)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < 1280)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < 900)
    )
    ii = np.flatnonzero(ok)
    order = ii[np.argsort(q[ii, 2])[::-1]]
    idx = np.full((900, 1280), -1)
    idx[xy[order, 1], xy[order, 0]] = order
    dis, nn = distance_transform_edt(idx < 0, return_indices=True)
    return dis, idx[nn[0], nn[1]]


sk = cv2.SIFT_create(9000, contrastThreshold=0.01)
ref = cv2.imread("images/3.jpg")
kr, fr = sk.detectAndCompute(ref, None)
world = []
dest = []
refs = []
for j in [2, 4, 1, 5, 0]:
    src = cv2.imread(f"images/{j}.jpg")
    k, f0 = sk.detectAndCompute(src, None)
    good = [
        x
        for x, y in cv2.BFMatcher().knnMatch(f0, fr, k=2)
        if x.distance < 0.76 * y.distance
    ]
    a = np.array([k[x.queryIdx].pt for x in good])
    b = np.array([kr[x.trainIdx].pt for x in good])
    ix = np.rint(a).astype(int)
    dis, idx = renderidx(R[j], C[j])
    hit = dis[ix[:, 1], ix[:, 0]] < 3
    n = idx[ix[hit, 1], ix[hit, 0]]
    world.extend(v[n])
    dest.extend(b[hit])
    refs.extend([x.trainIdx for k, x in enumerate(good) if hit[k]])
w = np.array(world)
b = np.array(dest)
test = ((b[:, 0] // 90 + 2 * (b[:, 1] // 100)) % 4) == 1
K = np.array([[f, 0, 640], [0, f, 450], [0, 0, 1.0]])
cv2.setRNGSeed(633)
ok, rv, tv, inl = cv2.solvePnPRansac(
    w[~test],
    b[~test],
    K,
    None,
    iterationsCount=6000,
    reprojectionError=8,
    flags=cv2.SOLVEPNP_EPNP,
)
r = cv2.Rodrigues(rv)[0]
c = (-r.T @ tv).ravel()
xy = project(w, r, c)
err = np.linalg.norm(xy - b, axis=1)
dis, k = renderidx(r, c)
img = ref[:, :, ::-1]
ph = color[k].copy()
ph[dis > 1.7] = [15, 22, 32]
yy, xx = np.indices(dis.shape)
keep = (dis < 1.5) & (((xx // 90 + 2 * (yy // 100)) % 4) == 1)
mae = np.mean(np.abs(ph[keep].astype(float) - img[keep]))
sheet = Image.new("RGB", (1080, 380))
sheet.paste(Image.fromarray(img).resize((540, 380)), (0, 0))
sheet.paste(Image.fromarray(ph).resize((540, 380)), (540, 0))
sheet.save(tag + "-independent.jpg")
record = dict(
    fit_inliers=len(inl),
    candidate_train=int((~test).sum()),
    test_feature_candidates=int(test.sum()),
    test_median_px=float(np.median(err[test])),
    test_under_6px=int((err[test] < 6).sum()),
    test_pixels=int(keep.sum()),
    rgb_mae_on_test_pixels=float(mae),
    C=c.tolist(),
    R=r.tolist(),
)
Path(tag + "-independent.json").write_text(json.dumps(record, indent=2))
print(record)
