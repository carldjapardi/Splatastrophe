"""Convert the mapped Palazzo Poli footprint source to a GeoJSON polygon."""

import json
import xml.etree.ElementTree as E
from pathlib import Path

r = Path.cwd()
xml = E.parse(r / "footprint.osm")
nodes = {
    n.get("id"): [float(n.get("lon")), float(n.get("lat"))] for n in xml.findall("node")
}
way = xml.find("way[@id='131235596']")
ring = [nodes[n.get("ref")] for n in way.findall("nd")]
(r / "palazzo-poli.geojson").write_text(
    json.dumps(
        dict(
            type="Feature",
            properties=dict(
                name="Palazzo Poli",
                osm_way=131235596,
                attribution="© OpenStreetMap contributors, ODbL 1.0",
            ),
            geometry=dict(type="Polygon", coordinates=[ring]),
        ),
        indent=2,
    )
)
