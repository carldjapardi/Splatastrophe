from register import *
from scipy.spatial import cKDTree
from scipy.optimize import differential_evolution, minimize

rng = np.random.default_rng(53)
t9 = tri[mats == 9]
mp = np.unique(np.round(t9[:, :, :2].reshape(-1, 2) / 1.25), axis=0) * 1.25
# Exclude isolated terracing and bounding perimeter points; the Ministry model
# also uses its wall material on part of the terrain boundary.
degree = cKDTree(mp).query_ball_point(mp, 7, return_length=True)
mp = mp[degree > 11]
r = json.load(open(d / "registration.json"))
mean = np.array(r["source_center"])
mp -= mean
osm = []
mapgroups = []
for xy, tags in ways:
    if tags.get("building") != "ruins":
        continue
    edge = []
    for a, b in zip(xy[:-1], xy[1:]):
        edge.extend(np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 1.5))))
    if len(edge):
        mapgroups.append(np.array(edge))
        osm.extend(edge)
osm = np.array(osm)
groups = np.arange(len(mapgroups))
train = np.concatenate([arr for i, arr in enumerate(mapgroups) if i % 5 != 0])
test = np.concatenate([arr for i, arr in enumerate(mapgroups) if i % 5 == 0])
src = cKDTree(mp)
tar = cKDTree(train)
sub = mp[::5]
tr = train[::4]


def R(a):
    a = np.deg2rad(a)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def loss(q):
    deg, sc, x, y = q
    a = sub @ R(deg) * sc + [x, y]
    b = (tr - [x, y]) @ R(-deg) / sc
    d1 = tar.query(a)[0]
    d2 = src.query(b)[0] * sc
    return np.minimum(d1, 13).mean() * 0.38 + np.minimum(d2, 23).mean() * 0.62


fit = differential_evolution(
    loss,
    [(5, 35), (0.73, 1.28), (25, 75), (-45, 5)],
    popsize=8,
    maxiter=40,
    tol=0.001,
    seed=19,
)
res = minimize(loss, fit.x, method="Nelder-Mead", options={"maxiter": 260})
q = res.x
for name, Q in [
    ("old", [r["rotation_degrees"], r["scale"], *r["translation"]]),
    ("refit", q),
]:
    deg, sc, x, y = Q
    a = mp @ R(deg) * sc + [x, y]
    tree = cKDTree(a)
    dt = tree.query(test)[0]
    print(
        name,
        Q,
        loss(Q),
        "test",
        np.percentile(dt, [25, 50, 75, 90]),
        "rev",
        np.percentile(cKDTree(osm).query(a)[0], [25, 50, 75, 90]),
    )
    if name == "refit":
        r.update(
            rotation_degrees=deg,
            scale=sc,
            translation=[x, y],
            heldout_buildings=int(np.sum(groups % 5 == 0)),
            heldout_boundary_samples=len(test),
            heldout_boundary_to_mesh_median_m=float(np.median(dt)),
            heldout_boundary_to_mesh_p90_m=float(np.percentile(dt, 90)),
        )
        (d / "registration2.json").write_text(json.dumps(r, indent=2))
    o = np.zeros((680, 680, 3), "uint8")
    for pts, c in [(osm, [255, 175, 45]), (a, [38, 190, 200])]:
        p = np.rint(pts * [1.8, -1.8] + [340, 340]).astype(int)
        ok = (p.min(1) >= 0) & (p.max(1) < 680)
        o[p[ok, 1], p[ok, 0]] = c
    Image.fromarray(o).save(d / (name + "-match2.png"))
