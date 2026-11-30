"""Digitized Cutty Sark lines, Union Docks drydock survey, January 1922.

Public-domain Library of Congress 24042398, image 62, 6980 x 3430 pixels.
Coordinates below refer to the unrotated full raster. They are the visible
waterline intersections in the longitudinal half-breadth drawing. Its center
line has a few pixels of fold/skew, recorded as its own measured curve.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

# Columns: scan x, local centerline, 2.5, 5, 10, 15, 20 ft WL, exposed upper sheer.
# The 20ft level is explicitly labeled in the scan and the 5ft intervals are
# independently visible on the transverse body drawing.
TABLE = np.array(
    [
        [1730, 2704, 2704, 2704, 2704, 2704, 2704, 2469],
        [1800, 2705, 2695, 2693, 2686, 2670, 2640, 2450],
        [1925, 2705, 2690, 2685, 2666, 2635, 2573, 2430],
        [2050, 2706, 2686, 2674, 2641, 2593, 2525, 2417],
        [2175, 2706, 2679, 2661, 2612, 2550, 2481, 2408],
        [2300, 2707, 2671, 2644, 2580, 2512, 2449, 2404],
        [2425, 2707, 2662, 2624, 2547, 2474, 2423, 2398],
        [2550, 2708, 2652, 2603, 2511, 2443, 2404, 2393],
        [2675, 2708, 2641, 2581, 2480, 2417, 2392, 2387],
        [2800, 2707, 2631, 2560, 2452, 2396, 2382, 2376],
        [2925, 2708, 2622, 2538, 2427, 2387, 2379, 2369],
        [3050, 2708, 2614, 2518, 2406, 2386, 2375, 2364],
        [3175, 2709, 2607, 2498, 2390, 2373, 2361, 2365],
        [3300, 2710, 2601, 2481, 2384, 2371, 2356, 2363],
        [3425, 2709, 2596, 2467, 2383, 2357, 2351, 2368],
        [3550, 2708, 2592, 2457, 2382, 2355, 2349, 2366],
        [3675, 2706, 2587, 2452, 2381, 2354, 2348, 2366],
        [3800, 2705, 2587, 2452, 2380, 2353, 2348, 2365],
        [3925, 2704, 2587, 2455, 2378, 2353, 2349, 2363],
        [4050, 2703, 2589, 2462, 2378, 2355, 2352, 2365],
        [4175, 2704, 2594, 2472, 2378, 2365, 2358, 2366],
        [4300, 2703, 2597, 2485, 2386, 2379, 2364, 2370],
        [4425, 2703, 2602, 2501, 2400, 2382, 2371, 2376],
        [4550, 2702, 2609, 2519, 2418, 2387, 2378, 2380],
        [4675, 2702, 2615, 2537, 2439, 2405, 2392, 2386],
        [4800, 2701, 2623, 2556, 2466, 2426, 2409, 2397],
        [4925, 2702, 2632, 2577, 2495, 2453, 2432, 2410],
        [5050, 2700, 2641, 2597, 2527, 2483, 2457, 2427],
        [5175, 2699, 2649, 2616, 2558, 2519, 2480, 2447],
        [5300, 2698, 2658, 2635, 2590, 2553, 2519, 2467],
        [5425, 2697, 2666, 2651, 2620, 2586, 2555, 2494],
        [5550, 2696, 2672, 2665, 2645, 2620, 2590, 2524],
        [5675, 2695, 2678, 2676, 2667, 2652, 2630, 2561],
        [5750, 2695, 2685, 2682, 2677, 2673, 2655, 2584],
        [5800, 2695, 2692, 2689, 2684, 2680, 2669, 2601],
        [5900, 2694, 2694, 2694, 2694, 2692, 2687, 2624],
        [6010, 2693, 2693, 2693, 2693, 2693, 2693, 2649],
    ],
    dtype=float,
)

# Outline of the visible weather deck/knee of the stern counter, half breadth.
UPPER_ENDS = np.array(
    [
        [1537, 0],
        [1552, 72],
        [1591, 141],
        [1637, 190],
        [1675, 211],
        [1729, 234],
        [6011, 44],
        [6050, 38],
        [6120, 20],
        [6175, 0],
    ]
)
# Main sheer, taken from the visible sheer/profile at the outer deck line.
SHEER = np.array(
    [
        [1537, 1254],
        [1750, 1264],
        [2000, 1273],
        [2500, 1288],
        [3000, 1299],
        [3500, 1302],
        [4000, 1301],
        [4500, 1288],
        [5000, 1256],
        [5500, 1206],
        [5900, 1157],
        [6175, 1108],
    ]
)
# Longitudinal registration measures the three mast feet in the plan and
# in the exterior model independently. Fore points toward positive native X.
PLAN_MAST = np.array([2477.0, 3533.0, 4804.0])
NATIVE_MAST = np.array([-0.28573063, -0.034375, 0.24969542])
X_SCALE, X_ORIGIN = np.polyfit(PLAN_MAST, NATIVE_MAST, 1)
BEAM_M = 10.97
METERS_PER_PIXEL = 0.5 * BEAM_M / 359.0
NATIVE_PER_M = 1 / 64.0
CENTER_Y = 0.009


# Original camera adjustment leaves a small longitudinal tilt in native up.
# Registered locally to the observed western strake and three exterior mast feet.
def keel_z(x):
    return -0.0735 - 0.047 * x


def stations(v, t):
    """Return both sides of the outline at vertical segment v and length fraction t."""
    levels = np.array([0.0, 0.762, 1.524, 3.048, 4.572, 6.096, 8.9])
    pixel_starts = [1720, 1721, 1722, 1724, 1727, 1730, 1537]
    pixel_ends = [5744, 5764, 5780, 5815, 5849, 5884, 6175]
    k = min(int(np.floor(v)), 5)
    weight = v - k
    profiles = []
    for level in (k, k + 1):
        x0, x1 = pixel_starts[level], pixel_ends[level]
        scanx = x0 + (x1 - x0) * t
        if level == 0:
            # Width across keel is recorded on the original body plan.
            breadth = np.minimum(0.185, np.minimum(t, 1 - t) * 80)
        else:
            xs = TABLE[:, 0]
            yb = TABLE[:, 1] - TABLE[:, level + 1]
            keep = (xs > x0) & (xs < x1)
            curve = np.column_stack([xs[keep], yb[keep]])
            if level == 6:
                curve = np.vstack(
                    [
                        curve,
                        UPPER_ENDS[(UPPER_ENDS[:, 0] > x0) & (UPPER_ENDS[:, 0] < x1)],
                    ]
                )
            curve = curve[np.argsort(curve[:, 0])]
            px = np.r_[x0, curve[:, 0], x1]
            py = np.r_[0.0, curve[:, 1], 0.0]
            breadth = np.maximum(PchipInterpolator(px, py)(scanx), 0) * METERS_PER_PIXEL
        x = scanx * X_SCALE + X_ORIGIN
        if level == 6:
            deck = PchipInterpolator(SHEER[:, 0], SHEER[:, 1])(scanx)
            height = (1903 - deck) * METERS_PER_PIXEL
        else:
            height = levels[level]
        profiles.append(
            np.column_stack(
                [x, breadth * NATIVE_PER_M, keel_z(x) + height * NATIVE_PER_M]
            )
        )
    return profiles[0] * (1 - weight) + profiles[1] * weight


def grid(n_long=841, n_vertical=144):
    t = np.linspace(0, 1, n_long)
    return np.stack([stations(v, t) for v in np.linspace(0, 6, n_vertical)])
