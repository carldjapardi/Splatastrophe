from moai import *
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

poses = json.load(open("poses.json"))
old = np.clip(
    (np.stack([raw[f"f_dc_{j}"] for j in range(3)], 1) * 0.28209479 + 0.5) * 255, 0, 255
)
base_l = old.mean(1)
data = {}
for k in ["t0", "t1", "t2"]:
    v = poses[k]["parameters"]
    im = imgs[k].astype(float)
    mh, mw = im.shape[:2]
    idx, ds, ij, depth, eye = idx_map(v, (mh, mw))
    x = ij[:, 0].clip(0, mw - 1)
    y = ij[:, 1].clip(0, mh - 1)
    silhouette = distance_transform_edt(masks[k])
    close = (
        (ij[:, 0] == x)
        & (ij[:, 1] == y)
        & (depth > 0)
        & (silhouette[y, x] > 3.5)
        & (ds[y, x] < 2.0)
    )
    normal_angle = np.abs(
        np.sum(
            N * (eye - P) / np.maximum(np.linalg.norm(eye - P, axis=1)[:, None], 1e-6),
            axis=1,
        )
    )
    zbuf = minimum_filter(np.where(ds < 1.75, depth[idx], 1e6), size=3)
    confidence = (
        close
        * np.clip(1 - (depth - zbuf[y, x]) / 0.030, 0, 1)
        * np.clip((normal_angle - 0.12) / 0.76, 0, 1)
        * np.clip((silhouette[y, x] - 3.5) / 8, 0, 1)
    )
    # Remove vegetation hues at the source boundary and camera overexposure.
    color = im[y, x, :]
    outside = (color[:, 1] > 1.05 * color[:, 0] + 8) | (
        color[:, 2] > 1.09 * color[:, 0] + 9
    )
    confidence[outside] = 0
    data[k] = dict(point_color=color, confidence=confidence)
    # Fit a natural stone exposure from interior points; source t0 is a stylized
    # warm image, so its chroma is excluded in favor of the two full-color views.
    print(
        k,
        int((confidence > 0.015).sum()),
        np.percentile(color[confidence > 0.20], [15, 50, 85], axis=0),
        flush=True,
    )
observed = data["t1"]["point_color"][data["t1"]["confidence"] > 0.22]
t1median = np.median(observed, axis=0)
# Target colors come from the two natural-light photographs. Lift the shadowed
# exposure using the scene's upper-middle stone tones, leaving white lichens bright.
canonical = np.percentile(observed, 83, axis=0)
print("canonical material", canonical, flush=True)
geometry = np.clip((base_l / np.median(base_l)) ** 0.62, 0.47, 1.46)
prior = np.clip(canonical[None, :] * geometry[:, None], 0, 255)
acc = np.zeros_like(prior)
cw = np.zeros(len(prior))
comb = []
for k in ["t1", "t2", "t0"]:
    im = imgs[k].astype("f")
    mask = masks[k].astype("f")
    w = cv2.GaussianBlur(mask, (0, 0), 8)
    smooth = cv2.GaussianBlur(im * mask[:, :, None], (0, 0), 8) / np.maximum(
        w[:, :, None], 0.02
    )
    v = poses[k]["parameters"]
    mh, mw = im.shape[:2]
    uv, _, _ = project(P, v)
    ij = np.rint(uv).astype("i")
    x = ij[:, 0].clip(0, mw - 1)
    y = ij[:, 1].clip(0, mh - 1)
    col = data[k]["point_color"]
    weight = data[k]["confidence"].copy()
    med = np.median(col[weight > 0.22], axis=0)
    # Pair the local measured stone relief with the scan's large-scale geometry
    # and a shared natural-light exposure to avoid painted silhouettes and seams.
    lum = col @ np.array([0.299, 0.587, 0.114])
    low = smooth[y, x] @ np.array([0.299, 0.587, 0.114])
    detail = np.clip((lum + 12) / (low + 12), 0.53, 1.68)
    if k == "t0":
        c = prior * detail[:, None] ** 0.77
        weight *= 0.53
    else:
        gain = np.clip(canonical / np.maximum(med, 1), 0.65, 2.5)
        adjusted = col * gain
        c = 0.73 * adjusted + 0.27 * prior * detail[:, None] ** 0.75
        if k == "t2":
            weight *= 0.70
    acc += weight[:, None] * c
    cw += weight
    comb.append(weight)
mix = np.clip(cw / 0.55, 0, 1)
out = prior * (1 - mix[:, None]) + acc / np.maximum(cw[:, None], 1e-8) * mix[:, None]
# Transfer only nearby low-frequency hue into a narrow occlusion boundary.
# Remote unobserved surfaces keep the photographed mean and scan shading.
tree = cKDTree(P[cw > 0.55][::4])
ee, ii = tree.query(P, k=4, workers=4)
nearest = np.median(out[cw > 0.55][::4][ii], axis=1)
out = (1 - (1 - mix) * np.clip(1 - ee[:, 0] / 0.075, 0, 1) * 0.5)[:, None] * out + (
    (1 - mix) * np.clip(1 - ee[:, 0] / 0.075, 0, 1) * 0.5
)[:, None] * nearest
updated = raw.copy()
for j in range(3):
    updated[f"f_dc_{j}"] = (np.clip(out[:, j], 0, 255) / 255 - 0.5) / 0.28209479
PlyData([PlyElement.describe(updated, "vertex")]).write("tukuturi.ply")
k = "1"
im = imgs[k].astype(float)
idx, ds, *_ = idx_map(poses[k]["parameters"], im.shape[:2])
m = (distance_transform_edt(masks[k]) > 6) & (ds < 1.8)
yy, xx = np.indices(m.shape)
measure = m & ((xx // 42 + 2 * (yy // 39)) % 4 == 3)


def metrics(pred):
    p = pred[idx]
    a = p[measure]
    b = im[measure]
    L = a.mean(1)
    truth = b.mean(1)
    return dict(
        mean_abs_rgb=float(np.mean(abs(a - b))),
        median_abs_rgb=float(np.median(abs(a - b))),
        gray_corr=float(np.corrcoef(L, truth)[0, 1]),
        mean_rgb=a.mean(0).tolist(),
    )


stats = dict(
    splats=len(P),
    geometry_byte_identical=all(
        np.array_equal(raw[s], updated[s])
        for s in raw.dtype.names
        if not s.startswith("f_dc")
    ),
    source_views=["t0", "t1", "t2"],
    heldout_view="1",
    heldout_pixels=int(measure.sum()),
    heldout_mean_rgb=im[measure].mean(0).tolist(),
    base=metrics(old),
    photo=metrics(out),
    directly_observed_any=int((cw > 0.025).sum()),
    high_confidence_direct=int((cw > 0.55).sum()),
    natural_mean=canonical.tolist(),
)
Path("metrics.json").write_text(json.dumps(stats, indent=2))
print(stats, flush=True)
s = Image.new("RGB", (3 * 320, 500))
dd = ImageDraw.Draw(s)
for j, (a, label) in enumerate(
    [
        (im, "Held-out photograph"),
        (old[idx], "Scan before"),
        (out[idx], "Photographic material"),
    ]
):
    a = a.astype("uint8")
    a[~m] = [15, 20, 25]
    f = Image.fromarray(a)
    f.thumbnail((320, 470))
    s.paste(f, (320 * j, 24))
    dd.text((320 * j + 5, 5), label, fill="white")
s.save("heldout.jpg", quality=94)
