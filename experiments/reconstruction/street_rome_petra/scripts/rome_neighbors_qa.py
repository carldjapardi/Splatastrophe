from romephoto import *


# Whole geometry and photographing stations frozen prior to these eight independent pictures.
def index_for(j):
    pix, z, _ = fits[j]
    ix = np.rint(pix).astype(int)
    mask = (
        (z > 0.02)
        & shell
        & (ix[:, 0] >= 0)
        & (ix[:, 0] < 1400)
        & (ix[:, 1] >= 0)
        & (ix[:, 1] < 1280)
    )
    ids = np.flatnonzero(mask)
    ii = ids[np.argsort(z[ids])[::-1]]
    out = np.full((1280, 1400), -1, "i")
    out[ix[ii, 1], ix[ii, 0]] = ii
    dist, nn = distance_transform_edt(out < 0, return_indices=True)
    out = out[nn[0], nn[1]]
    out[dist > 4] = -1
    return out


# Calibrate the base capture's bluish stone color with robust measurements from directly
# seen, moderately bright stone, avoiding holes and greens. Preserve the pre-existing detail.
ids = np.flatnonzero(mix > 0.65)
target = weighted[ids] / total[ids, None]
ok = (
    (target.mean(1) > 0.30)
    & (target.mean(1) < 0.79)
    & (target.max(1) - target.min(1) < 0.31)
    & (c0[ids].mean(1) > 0.29)
    & (c0[ids].mean(1) < 0.77)
)
gain = np.median((target[ok] + 0.03) / (c0[ids[ok]] + 0.03), axis=0)
gain = np.clip(gain, 0.87, 1.30)
balanced = np.clip(c0 * gain, 0, 1)
photo = weighted / np.maximum(total[:, None], 1e-8)
# Fade near visibility boundaries, instead of abruptly recoloring edge splats.
blend = 0.50 * mix
winter = balanced * (1 - blend[:, None]) + photo * blend[:, None]
newraw = PlyData.read("rome-base.ply")["vertex"].data.copy()
for ch in range(3):
    newraw[f"f_dc_{ch}"] = (winter[:, ch] - 0.5) / 0.28209479
PlyData([PlyElement.describe(newraw[keep], "vertex")]).write("colosseum-final.ply")
metrics = []
sk = cv2.SIFT_create(10000, contrastThreshold=0.020)
meta = json.load(open("rome-neighbors/manifest.json"))["panoramas"]
for j in range(3):
    src = cv2.imread(f"rome-photos/{j}.jpg")
    mask = np.zeros(src.shape[:2], "u1")
    cv2.fillPoly(
        mask, [np.rint(np.array(photo_region[j]) * 1400 / 550).astype(int)], 255
    )
    kp, df = sk.detectAndCompute(src, mask)
    imap = index_for(j)
    for k in [2 * j, 2 * j + 1]:
        img = cv2.imread(f"rome-neighbors/perspective/{k}.jpg")
        ky, fy = sk.detectAndCompute(img, None)
        good = [
            a
            for a, b in cv2.BFMatcher().knnMatch(df, fy, k=2)
            if a.distance < 0.76 * b.distance
        ]
        pa = np.float32([kp[g.queryIdx].pt for g in good])
        pb = np.float32([ky[g.trainIdx].pt for g in good])
        ij = np.rint(pa).astype(int)
        ids = imap[ij[:, 1], ij[:, 0]]
        good = (ids >= 0) & (np.linalg.norm(pa - pb, axis=1) < 430)
        ids = ids[good]
        pa = pa[good]
        pb = pb[good]
        val = ((pb[:, 0] // 120 + 2 * (pb[:, 1] // 110)) % 4) == 1
        if (~val).sum() < 8:
            continue
        ok, rv, tv, ins = cv2.solvePnPRansac(
            v[ids[~val]].astype("d"),
            pb[~val].astype("d"),
            K,
            None,
            iterationsCount=2000,
            reprojectionError=8,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok:
            continue
        R = cv2.Rodrigues(rv)[0]
        C = (-R.T @ tv).ravel()
        q = (v - C) @ R.T
        pix = q[:, :2] / np.maximum(q[:, 2:], 1e-7) * K[0, 0] + [700, 640]
        err = np.linalg.norm(pix[ids] - pb, axis=1)
        ix = np.rint(pix).astype(int)
        z = q[:, 2]
        mask = (
            (z > 0.02)
            & shell
            & (ix[:, 0] >= 0)
            & (ix[:, 0] < 1400)
            & (ix[:, 1] >= 0)
            & (ix[:, 1] < 1280)
            & (mix > 0.70)
        )
        aids = np.flatnonzero(mask)
        depth = np.full((1280, 1400), np.inf, "f")
        np.minimum.at(depth, (ix[aids, 1], ix[aids, 0]), z[aids])
        depth = minimum_filter(depth, size=5)
        aids = aids[
            (z[aids] - depth[ix[aids, 1], ix[aids, 0]] < 0.008)
            & (((ix[aids, 0] // 120 + 2 * (ix[aids, 1] // 110)) % 4) == 1)
        ]
        ref = img[ix[aids, 1], ix[aids, 0]][:, ::-1] / 255
        rr = lambda c: float(np.mean(abs(c[aids] - ref)) * 255)
        metrics.append(
            dict(
                station=k,
                source=j,
                pnp_inliers=len(ins),
                heldout_candidates=int(val.sum()),
                heldout_median_px=float(np.median(err[val])),
                seen_splat_observations=len(aids),
                base_mae=rr(c0),
                strong_transfer_mae=rr(rgb),
                final_mae=rr(winter),
            )
        )
        print(metrics[-1], flush=True)
Path("colosseum-independent.json").write_text(
    json.dumps(
        dict(
            gains=gain.tolist(),
            measurements=metrics,
            Google_appearance_samples=int(np.sum(mix > 0.05)),
            output=int(keep.sum()),
        ),
        indent=2,
    )
)
