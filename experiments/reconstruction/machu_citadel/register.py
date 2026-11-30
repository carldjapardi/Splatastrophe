import os
from pathlib import Path
import struct, json, numpy as np, cv2, xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

d = Path(os.environ.get("MACHU_WORKSPACE", "/tmp/trevi-stitch/machu"))
buf = (d / "site.glb").read_bytes()
length = struct.unpack_from("<I", buf, 12)[0]
g = json.loads(buf[20 : 20 + length])
binary = buf[28 + length :]


def acc(i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    dt = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
    n = {"VEC2": 2, "VEC3": 3, "SCALAR": 1}[a["type"]]
    return np.ndarray(
        (a["count"], n),
        dtype=dt,
        buffer=binary,
        offset=v.get("byteOffset", 0) + a.get("byteOffset", 0),
        strides=(v.get("byteStride", n * np.dtype(dt).itemsize), np.dtype(dt).itemsize),
    )


tri = []
mats = []
for m in g["meshes"]:
    for p in m["primitives"]:
        v = acc(p["attributes"]["POSITION"]) / 100
        f = acc(p["indices"]).reshape(-1, 3)
        tri.extend(v[f])
        mats.extend([p["material"]] * len(f))
tri = np.array(tri)
mats = np.array(mats)
t = ET.parse(d / "citadel.osm").getroot()
geo = {
    v.get("id"): [float(v.get("lon")), float(v.get("lat"))] for v in t.findall("node")
}
ref = [-72.54524, -13.16343]
metric = [108350, 110650]
ways = []
for w in t.findall("way"):
    tag = {k.get("k"): k.get("v") for k in w.findall("tag")}
    nd = [n.get("ref") for n in w.findall("nd")]
    xy = (np.array([geo[n] for n in nd]) - ref) * metric
    if (abs(xy).min(0) < [240, 450]).all():
        ways.append((xy, tag))
