"""Rebuild the photographed west elevation of Palazzo Poli."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from ..survey_landmarks import save
from .camera import grid, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--central", required=True, type=Path)
    parser.add_argument("--south", required=True, type=Path)
    parser.add_argument("--base-ply", required=True, type=Path)
    args = parser.parse_args()
    params = json.loads((Path(__file__).parent / "training-cameras.json").read_text())
    a = np.array(params["central"])
    south = np.array(params["south"])
    w, h = 1217, 957
    g = grid(w, h)
    src0 = cv2.imread(str(args.central))
    src1 = cv2.imread(str(args.south))
    if src0 is None or src1 is None:
        parser.error("Both panorama files must be readable images.")
    C = sample(src0, a, g, (h, w))
    S = sample(src1, south, g, (h, w))
    del src0, src1
    # Estimate a small continuous rectification correction from shared static architectural features.
    sift = cv2.SIFT_create(18000, contrastThreshold=0.013)
    kC, fC = sift.detectAndCompute(C, None)
    kS, fS = sift.detectAndCompute(S, None)
    if fC is None or fS is None:
        parser.error("Both panoramas need recognizable facade features.")
    pairs = cv2.BFMatcher().knnMatch(fS, fC, k=2)
    matches = [m for m, n in pairs if m.distance < 0.79 * n.distance]
    p = np.array([kS[m.queryIdx].pt for m in matches])
    q = np.array([kC[m.trainIdx].pt for m in matches])
    dist = np.linalg.norm(p - q, axis=1)
    use = dist < w * 0.060
    p = p[use]
    q = q[use]
    # Reject locally inconsistent match displacements; never extrapolate to manufacture missing pixels.
    if len(p) < 14:
        parser.error("The two camera views lack shared facade features.")
    tree = cKDTree(p)
    delta = q - p
    local = np.median(delta[tree.query(p, k=9)[1]], axis=1)
    ok = np.linalg.norm(delta - local, axis=1) < 6.5
    p = p[ok]
    q = q[ok]
    if len(p) < 14:
        parser.error("Too few feature matches survived the local consistency check.")
    y, x = np.indices((h, w), dtype="f")
    small = np.stack(
        np.meshgrid(np.linspace(0, w - 1, 121), np.linspace(0, h - 1, 96)), axis=-1
    )
    ds, idx = cKDTree(p).query(small.reshape(-1, 2), k=14)
    wt = 1 / (ds + 3) ** 2
    moved = (wt[:, :, None] * (q - p)[idx]).sum(1) / wt.sum(1)[:, None]
    disp = cv2.resize(
        moved.reshape(96, 121, 2).astype("f"), (w, h), interpolation=cv2.INTER_LINEAR
    )
    Cwarp = cv2.remap(C, x + disp[:, :, 0], y + disp[:, :, 1], cv2.INTER_LINEAR)
    # Masks in normalized 769×601 coordinates, traced independently on each registered photo.
    xx = x * 768 / (w - 1)
    yy = y * 600 / (h - 1)

    def mask(polys):
        v = np.zeros((h, w), np.uint8)
        for poly in polys:
            cv2.fillPoly(
                v,
                [np.rint(np.array(poly) * [(w - 1) / 768, (h - 1) / 600]).astype(int)],
                255,
            )
        return v > 0

    # South-facing camera sees the artwork more squarely. Central fills the south camera's vehicle,
    # sign/lamppost and vertical wire only where the actual image pixels are valid.
    southblock = mask(
        [
            [(694, 531), (767, 518), (768, 599), (677, 600)],
            [(340, 599), (350, 599), (419, 0), (410, 0)],
            [
                (518, 600),
                (532, 568),
                (536, 508),
                (538, 491),
                (547, 489),
                (552, 516),
                (552, 600),
            ],
            [
                (514, 494),
                (538, 442),
                (551, 417),
                (532, 383),
                (534, 354),
                (553, 350),
                (563, 373),
                (565, 408),
                (554, 428),
                (530, 485),
                (527, 504),
            ],
            [(211, 600), (226, 528), (249, 527), (241, 598)],
        ]
    )
    centerblock = mask(
        [
            [(543, 503), (542, 485), (586, 481), (603, 492), (605, 509), (553, 518)],
            [
                (549, 414),
                (562, 394),
                (673, 335),
                (640, 321),
                (653, 298),
                (725, 277),
                (740, 296),
                (718, 324),
                (688, 343),
                (603, 387),
                (566, 410),
                (554, 426),
            ],
            [(220, 600), (230, 532), (263, 528), (257, 600)],
        ]
    )
    cw = (
        cv2.remap(
            centerblock.astype("uint8"),
            x + disp[:, :, 0],
            y + disp[:, :, 1],
            cv2.INTER_NEAREST,
        )
        > 0
    )
    # Use the south camera, filling its masked pixels from the central camera.
    weight = np.where(southblock, 1, 0.0)
    weight = np.where(cw, 0, weight)
    rgb = (weight[:, :, None] * Cwarp + (1 - weight[:, :, None]) * S).astype("uint8")
    # Keep all new carrier points on confidently observed west wall. Exclude adjacent building's
    # pilasters and vehicle/streetscape, and terminate the face at its photographed cornice.
    inside = (
        (xx > np.interp(yy, [0, 100, 400, 600], [68, 58, 25, 13]))
        & (xx < np.interp(yy, [0, 150, 600], [723, 736, 743]))
        & (
            yy
            > np.interp(xx[0], [0, 180, 480, 720, 769], [99, 88, 93, 105, 110])[None, :]
        )
        & (yy < 590)
    )
    inside &= ~(southblock & cw)
    # Map the visible wall between street grade and the mapped eave; keep soffit/ridge in
    # the existing survey. No overhead/foreshortened underside is flattened onto the west face.
    eavetop = np.interp(xx[0], [0, 180, 480, 720, 769], [99, 88, 93, 105, 110])
    street = 596.0
    z_native = 6.14 + (19.38 - 6.14) * (street - yy) / (street - eavetop[None, :])
    corner = np.array([12.483532, 41.901138])
    sw = np.array([12.482966, 41.900988])
    nw = np.array([12.48286, 41.901216])
    metric = np.array([82946, 111079])
    ax = (sw - corner) * metric
    lenf = np.linalg.norm(ax)
    ax /= lenf
    inward = np.array([ax[1], -ax[0]])
    scale = 31.25 / lenf
    westvec = (nw - sw) * metric
    westvec /= np.linalg.norm(westvec)
    met = (sw - corner) * metric + g[:, 0, None] * westvec
    X = (7.05 + scale * (met @ inward)).reshape(h, w)
    Y = (-15.82 + scale * (met @ ax)).reshape(h, w)
    sel = inside.copy()
    sel[1::2, 1::2] = False
    pos = np.stack((X[sel], Y[sel] + 0.06, z_native[sel]), 1)
    n = np.tile([-0.02, 0.9998, 0], (len(pos), 1))
    save(Path("west-photography.ply"), pos, n, rgb[sel, ::-1] / 255, scale * 0.023)
    base = PlyData.read(str(args.base_ply))["vertex"].data
    patch = PlyData.read("west-photography.ply")["vertex"].data
    PlyData([PlyElement.describe(np.concatenate([base, patch]), "vertex")]).write(
        "west.ply"
    )
    preview = rgb.copy()
    preview[~inside] = [60, 60, 60]
    cv2.imwrite("registered-source.jpg", preview)
    cv2.imwrite("source-mask.png", inside.astype("uint8") * 255)
    cv2.imwrite("source-weight.png", (weight * 255).astype("uint8"))
    print(
        "accepted matched controls",
        len(p),
        "median native rectification px",
        np.median(np.linalg.norm(q - p, axis=1)),
        "new splats",
        int(sel.sum()),
    )


if __name__ == "__main__":
    main()
