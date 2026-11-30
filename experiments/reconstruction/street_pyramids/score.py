import numpy as np, cv2, json, hashlib
from PIL import Image, ImageDraw
from prep import D

for name in ["giza", "castillo"]:
    out = D / (name + "-output")
    rgb = cv2.imread(str(out / "heldout-photo.jpg"))[:, :, ::-1]
    predicted = cv2.imread(str(out / "renders/eval-render-00000.png"))[:, :, ::-1]
    if name == "giza":
        poly = [
            [314, 334],
            [322, 326],
            [342, 308],
            [355, 296],
            [377, 277],
            [400, 258],
            [404, 258],
            [428, 278],
            [452, 298],
            [477, 320],
            [493, 328],
            [490, 332],
            [397, 340],
        ]
        poly = (np.array(poly) - [400, 300]) * 2.65 + [400, 300]
        # Former boat museum obscures the low southeast corner.
        obsc = [
            (np.array([[456, 323], [511, 320], [510, 350], [455, 350]]) - [400, 300])
            * 2.65
            + [400, 300]
        ]
    else:
        poly = [
            [5, 393],
            [21, 376],
            [57, 367],
            [64, 351],
            [105, 340],
            [117, 324],
            [146, 319],
            [158, 299],
            [187, 295],
            [202, 276],
            [226, 273],
            [236, 259],
            [259, 256],
            [267, 244],
            [291, 240],
            [305, 219],
            [326, 216],
            [331, 207],
            [332, 178],
            [417, 183],
            [418, 208],
            [435, 213],
            [447, 222],
            [466, 228],
            [481, 242],
            [502, 246],
            [528, 264],
            [544, 269],
            [568, 289],
            [594, 294],
            [611, 308],
            [634, 315],
            [651, 329],
            [665, 338],
            [518, 361],
            [362, 379],
        ]
        obsc = [
            [
                [0, 226],
                [134, 225],
                [131, 279],
                [107, 313],
                [84, 354],
                [56, 367],
                [0, 374],
            ]
        ]
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(poly)], 1)
    valid = np.ones_like(mask)
    for ex in obsc:
        cv2.fillPoly(valid, [np.int32(ex)], 0)
    pred = predicted.max(2) > 14
    iou = ((mask > 0) & pred & (valid > 0)).sum() / (
        ((mask > 0) | pred) & (valid > 0)
    ).sum()
    interior = (cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0) & pred & (valid > 0)
    a = rgb[interior].astype(float)
    b = predicted[interior].astype(float)
    data = json.loads((out / "sources.json").read_text())
    data["check"] = dict(
        valid_pixels=int(interior.sum()),
        silhouette_iou=float(iou),
        rgb_mae=float(abs(a - b).mean()),
        best_constant_rgb_mae=float(abs(a - np.median(a, axis=0)).mean()),
        sog_sha256=hashlib.sha256((out / "model.sog").read_bytes()).hexdigest(),
    )
    (out / "sources.json").write_text(json.dumps(data, indent=2))
    sheet = Image.new("RGB", (960, 378), (245, 243, 237))
    draw = ImageDraw.Draw(sheet)
    for i, img in enumerate([Image.fromarray(rgb), Image.fromarray(predicted)]):
        img.thumbnail((480, 360))
        sheet.paste(img, (i * 480, 0))
        draw.text(
            (i * 480 + 10, 361),
            [
                "Independent Street View photograph · Google",
                "Export from the matched camera",
            ][i],
            fill="black",
        )
    sheet.save(out / "matched.jpg", quality=92)
    img = Image.open(out / "renders/eval-render-00001.png").convert("RGB")
    box = img.getbbox()
    img = img.crop(box)
    img.thumbnail((380, 280))
    canvas = Image.new("RGB", (400, 300))
    canvas.paste(img, ((400 - img.width) // 2, (300 - img.height) // 2))
    canvas.save(out / "thumbnail.webp", quality=91)
    print(name, data["check"])
