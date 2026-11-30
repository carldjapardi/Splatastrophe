import json
from pathlib import Path
import numpy as np
from PIL import Image

r = Path("/tmp/street-rome-petra/colosseum-final-orbit")
(r / "images").mkdir(parents=True, exist_ok=True)
frames = []
views = [
    ([0.85, 0.98, 0.70], [0, 0, 0.19], 680),
    ([-0.82, 0.93, 0.45], [0, 0, 0.18], 670),
    ([0.35, -1.18, 0.53], [0, 0, 0.18], 680),
    ([0.50, 0.62, 1.12], [0, 0, 0.18], 650),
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
