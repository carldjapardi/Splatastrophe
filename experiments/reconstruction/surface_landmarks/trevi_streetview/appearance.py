"""Balance the two registered photographs in their observed overlap."""

import cv2
import numpy as np


def composite(central, south, center_block, south_block):
    central = central.astype(np.float32)
    south = south.astype(np.float32)
    overlap = (~center_block & ~south_block).astype(np.float32)
    # Low-pass the color disagreement on common observations. Clipping limits
    # the influence of displaced shutters, traffic and strong shadow edges.
    difference = np.clip(south - central, -48, 48)
    support = cv2.GaussianBlur(overlap, (0, 0), 21)
    offset = cv2.GaussianBlur(difference * overlap[..., None], (0, 0), 21)
    central += offset / np.maximum(support[..., None], 0.01)
    outside = cv2.distanceTransform((~south_block).astype(np.uint8), cv2.DIST_L2, 5)
    available = cv2.distanceTransform((~center_block).astype(np.uint8), cv2.DIST_L2, 5)
    # Expand each substitution into valid shared pixels, with smooth endpoints.
    weight = np.clip(1 - outside / 19, 0, 1)
    weight *= weight * (3 - 2 * weight)
    weight *= np.clip(available / 8, 0, 1)
    weight[south_block & ~center_block] = 1
    merged = south + weight[..., None] * (central - south)
    lab = cv2.cvtColor(np.clip(merged / 255, 0, 1), cv2.COLOR_BGR2Lab)
    light, a, b = cv2.split(lab)
    # Local illumination correction on midtones. The two ramps protect deep
    # apertures and near-white cornices; the original fine texture is retained.
    broad = cv2.GaussianBlur(light, (0, 0), 13)
    masonry = np.clip((light - 18) / 23, 0, 1) * np.clip((96 - light) / 18, 0, 1)
    light += masonry * np.clip((75 - broad) * .12, 0, 4)
    # Blue skylight is strongest in shade. Warm those pixels selectively while
    # preserving the warm chroma measured across the pink plaster.
    cool = np.clip((9 - b) / 13, 0, 1)
    b += masonry * (3.8 * cool)
    a += masonry * .45
    result = cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_Lab2BGR)
    return np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8), weight
