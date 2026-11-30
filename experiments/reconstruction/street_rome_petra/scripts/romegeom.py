from raster import *
import json, xml.etree.ElementTree as E

v, c = read("rome-base.ply")
xml = E.parse("colosseum.osm")
nodes = {
    p.get("id"): [float(p.get("lon")), float(p.get("lat"))] for p in xml.findall("node")
}
ring = []
for m in xml.find("relation[@id='1834818']").findall("member"):
    w = xml.find("way[@id='%s']" % m.get("ref"))
    ring.extend([nodes[nd.get("ref")] for nd in w.findall("nd")])
ref = np.array([12.49223, 41.89021])
metric = np.array([82965, 111079])
geo = (np.array(ring) - ref) * metric


# Outer footprint is an irregular ellipse: fit world XY then inspect against the preserved high wall.
def axes(p):
    (cx, cy), (a, b), theta = cv2.fitEllipse(p.astype("f"))
    th = np.deg2rad(theta + 90)
    u = np.array([np.cos(th), np.sin(th)])
    if u[0] < 0:
        u *= -1
    return np.array([cx, cy]), u, np.array([-u[1], u[0]]), np.array([b / 2, a / 2])


gc, gx, gy, gr = axes(geo)
print("physical", gc, gx, gy, gr)
# Fit model's edge at regular azimuth intervals using occupied outer-ring splats above foundation.
p = v[(v[:, 2] > 0.088) & (v[:, 2] < 0.30), :2]
ang = np.arctan2(p[:, 1], p[:, 0])
rad = np.linalg.norm(p, axis=1)
edges = []
for t in np.linspace(-np.pi, np.pi, 120, endpoint=False):
    inds = np.where(abs(np.angle(np.exp(1j * (ang - t)))) < 0.025)[0]
    i = inds[np.argsort(rad[inds])[int(0.987 * len(inds))]]
    edges.append(p[i])
mc, mx, my, mr = axes(np.array(edges))
print("model", mc, mx, my, mr)


def mapxy(ll):
    en = (np.array(ll) - ref) * metric - gc
    return mc + (en @ gx / gr[0]) * mr[0] * mx + (en @ gy / gr[1]) * mr[1] * my


def physdirection(d):
    return (d @ gx / gr[0]) * mr[0] * mx + (d @ gy / gr[1]) * mr[1] * my


meta = json.load(open("rome-high/manifest.json"))["panoramas"]
cam = []
for row, frac in zip(meta, [0.312, 0.225, 0.815, 0.792]):
    r = row["camera"]
    eye_xy = mapxy([r["lng"], r["lat"]])
    az = np.deg2rad(r["heading"] + 360 * (frac - 0.5))
    world_dir = physdirection(np.array([np.sin(az), np.cos(az)]))
    cam.append([*eye_xy, az])
    print(
        row["name"],
        "eye",
        eye_xy.round(3),
        "dir",
        np.round(world_dir / np.linalg.norm(world_dir), 2),
        "look",
        np.round((mc - eye_xy) / np.linalg.norm(mc - eye_xy), 2),
    )
