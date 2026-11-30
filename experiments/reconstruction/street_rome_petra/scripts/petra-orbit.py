import json
from pathlib import Path
import numpy as np
from PIL import Image

r = Path("/tmp/street-rome-petra/petra-orbit")
(r / "images").mkdir(parents=True, exist_ok=True)
frames = []
views = [
    ([-0.34, -1.50, 0.30], [0.00, 0.015, 0.49], 575),
    ([0.42, -1.42, 0.58], [0, 0.02, 0.5], 550),
    ([-0.65, -1.38, 0.70], [0, 0, 0.48], 560),
    ([0.0, -1.65, 0.75], [0, 0, 0.51], 600),
]
for i, (eye, center, f) in enumerate(views + views[:2]):
    back = np.subtract(eye, center).astype(float)
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, up, back], 1)
    pose[:3, 3] = np.array(eye)
    path = "images/" + ("eval" if i < 4 else "train") + f"_{i:02}.jpg"
    Image.new("RGB", (720, 480)).save(r / path)
    frames.append(
        dict(
            file_path=path,
            transform_matrix=pose.tolist(),
            w=720,
            h=480,
            fl_x=f,
            fl_y=f,
            cx=360,
            cy=240,
        )
    )
(r / "transforms.json").write_text(
    json.dumps(dict(camera_model="OPENCV", frames=frames))
)
