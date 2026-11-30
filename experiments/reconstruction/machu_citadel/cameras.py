from cam import *
import shutil
from PIL import Image

out = d / "orbit"
(out / "images").mkdir(exist_ok=True, parents=True)
cam = json.load(open(d / "photo-camera.json"))
b = basis(cam["az"], cam["pitch"])
poses = []


def put(eye, b, f, w, h, tag):
    m = np.eye(4)
    m[:3, :3] = np.stack([b[0], b[1], -b[2]], 1)
    m[:3, 3] = eye
    path = "images/" + tag + ".jpg"
    Image.new("RGB", (w, h)).save(out / path)
    poses.append(
        dict(
            file_path=path,
            transform_matrix=m.tolist(),
            fl_x=f,
            fl_y=f,
            w=w,
            h=h,
            cx=w / 2,
            cy=h / 2,
        )
    )


put(cam["eye"], b, cam["f"], 700, 683, "eval0")


def push(eye, target, f, tag):
    back = np.subtract(eye, target).astype(float)
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    put(eye, [right, up, -back], f, 800, 600, tag)


push([110, -440, 230], [-25, 140, 78], 610, "eval1")
push([280, -310, 330], [12, -18, 35], 690, "eval2")
push([-350, -310, 280], [25, -10, 35], 720, "eval3")
push([500, 380, 590], [-25, 350, 42], 510, "eval4")
push([12, -220, 140], [12, 0, 36], 620, "eval5")
push([8, -320, 165], [-1, 200, 85], 650, "eval6")
push([15, -210, 130], [6, 80, 60], 570, "eval7")
push([26, -321, 108], [19, 100, 40], 980, "eval8")
push([-20, -195, 190], [7, 50, 48], 638, "eval9")
push([95, -180, 180], [5, 42, 35], 620, "evalA")
push([-150, -145, 175], [6, 42, 23], 650, "evalB")
push([15, -90, 160], [22, 68, 35], 610, "evalC")
push([-85, -235, 143], [-14, 95, 85], 725, "evalD")
push([-65, -185, 138], [0, 70, 80], 725, "evalE")
push([-115, -200, 170], [8, 80, 77], 725, "evalF")
push([-70, -210, 185], [0, 115, 100], 724, "evalG")
push([-55, -225, 180], [-5, 120, 100], 724, "evalH")
push([110, -440, 230], [-25, 140, 78], 610, "train1")
push([280, -310, 330], [12, -18, 35], 690, "train2")
(out / "transforms.json").write_text(
    json.dumps(dict(camera_model="OPENCV", frames=poses))
)
