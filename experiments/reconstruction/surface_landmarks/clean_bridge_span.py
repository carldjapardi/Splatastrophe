"""Cull competing survey returns on the completed Golden Gate main span."""

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


def clean(source: Path, output: Path) -> None:
    data = PlyData.read(source)["vertex"].data.copy()
    xyz = np.column_stack([data[k] for k in "xyz"]) * 2000
    x, y, z = xyz.T
    radius = np.exp(data["scale_0"]) * 2000
    raw = np.isclose(radius, 0.92, atol=0.001)
    surveyed = raw & (abs(x) < 598)
    complete = ~raw & (abs(x) < 605)
    # The projected deck has an exactly known 0.60 x 0.42 m grid; recover
    # its centerline height without relying on traffic returns.
    centerline = xyz[
        complete & (abs(y - 0.06) < 0.001) & np.isclose(radius, 0.52, atol=0.001)
    ]
    if not len(centerline):
        raise ValueError("Expected the completed bridge deck grid")
    centerline = centerline[np.argsort(centerline[:, 0])]
    level = z - np.interp(x, centerline[:, 0], centerline[:, 2])
    # Find distance to the interpolated cable, hangers, lower chord and side
    # truss. Exclude road points from this test; the road gets its own gate.
    framing = complete & (abs(abs(y) - 13.25) < 0.001)
    if not framing.any():
        raise ValueError("Expected the modeled main-span framing")
    distance = cKDTree(xyz[framing]).query(xyz[surveyed], workers=2)[0]
    near_frame = np.zeros(len(x), bool)
    near_frame[surveyed] = distance <= 0.85
    # Keep returns on the deck itself and survey-only underside crossmembers.
    # Competing raw returns remain at road level with the original color.
    pavement = (abs(y) < 13.6) & (abs(level) < 0.58)
    inner_underside = (abs(y) < 11.75) & (level < -1.4)
    reject = surveyed & ~(near_frame | pavement | inner_underside)
    # On existing explicit steel, the broad 0.92 m survey footprints can
    # protrude into open bays even when their centers pass the geometric gate.
    # Narrow only those redundant footprints, leaving the original directions,
    # appearance, opacity and every modeled member intact.
    trim = surveyed & near_frame & ~pavement & ~inner_underside
    for k in ("scale_0", "scale_1", "scale_2"):
        data[k][trim] += np.log(0.44 / 0.92)
    if reject.sum() == 0:
        raise ValueError("Expected bridge-road and 0.92 m LiDAR layers")
    PlyData([PlyElement.describe(data[~reject], "vertex")]).write(output)
    print(
        json.dumps(
            dict(
                before=len(data),
                after=int((~reject).sum()),
                culled=int(reject.sum()),
                narrowed=int(trim.sum()),
                retained_appearance_changes=0,
                preserved_completed_samples=int((~raw).sum()),
                culled_above_deck=int(np.sum(reject & (level > 0.58))),
                culled_in_deck_band=int(np.sum(reject & (abs(level) <= 0.58))),
                culled_below_deck=int(np.sum(reject & (level < -0.58))),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    clean(**vars(p.parse_args()))
