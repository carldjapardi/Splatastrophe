import json
from pathlib import Path
import numpy as np
from PIL import Image

out = Path("orbit")
(out / "images").mkdir(parents=True, exist_ok=True)
frames = []
angles = [(247, 4), (196, 5), (109, 8), (338, 6)]
for i, (yaw, pitch) in enumerate(angles + angles[:2]):
    a = np.deg2rad(yaw)
    b = np.deg2rad(pitch)
    center = np.array([0, 0, 1.43])
    back = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    eye = center + back * 5.25
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[:3, :3] = np.stack([right, up, back], 1)
    m[:3, 3] = eye
    name = f"images/{'eval' if i < 4 else 'train'}_{i:02}.jpg"
    Image.new("RGB", (680, 510)).save(out / name)
    frames.append(
        dict(
            file_path=name,
            transform_matrix=m.tolist(),
            w=680,
            h=510,
            fl_x=665,
            fl_y=665,
            cx=340,
            cy=255,
        )
    )
(out / "transforms.json").write_text(
    json.dumps(dict(camera_model="OPENCV", frames=frames))
)
