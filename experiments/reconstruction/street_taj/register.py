"""Register a Street View crop against calibrated photographs and a SOG surface."""
import argparse
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def load_surface(asset):
    with zipfile.ZipFile(asset) as archive:
        meta = json.loads(archive.read("meta.json"))

        def decode(name):
            return np.asarray(Image.open(io.BytesIO(archive.read(name)))).reshape(-1, 4)[:meta["count"]]

        fields = meta["means"]
        low, high = (decode(name)[:, :3].astype("f") for name in fields["files"])
        fraction = (low + 256 * high) / 65535
        encoded = fraction * (np.array(fields["maxs"]) - fields["mins"]) + fields["mins"]
        xyz = (np.sign(encoded) * np.expm1(abs(encoded))).astype("f")
        alpha = decode(meta["sh0"]["files"][0])[:, 3]
    return xyz, alpha


def get_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    points, descriptors = cv2.SIFT_create(nfeatures=5000, contrastThreshold=.018).detectAndCompute(gray, None)
    return np.array([key.pt for key in points], "f"), descriptors


def surface_map(xyz, f):
    pose = np.asarray(f["transform_matrix"], "f")
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    depth = -camera[:, 2]
    proj = camera[:, :2] / np.maximum(depth[:, None], .001)
    proj[:, 1] *= -1
    r = np.minimum(np.sum(proj**2, axis=1), 100)
    proj *= (1 + f.get("k1", 0)*r + f.get("k2", 0)*r**2 + f.get("k3", 0)*r**3)[:, None]
    xy = np.rint(proj * [f["fl_x"], f["fl_y"]] + [f["cx"], f["cy"]]).astype(int)
    h, w = f["h"], f["w"]
    x, y = xy.T
    ok = (depth > .02) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ids = np.flatnonzero(ok)
    buf = np.full(w*h, np.inf, "f")
    offsets = y[ids]*w+x[ids]
    np.minimum.at(buf, offsets, depth[ids])
    near = depth[ids] == buf[offsets]
    idx = np.full(w*h, -1, dtype=int)
    idx[offsets[near]] = ids[near]
    idx = idx.reshape(h,w)
    distance, nn = distance_transform_edt(idx == -1, return_indices=True)
    return idx[tuple(nn)], distance


def register(asset, cameras, photo, sectors, fov, output):
    xyz, alpha = load_surface(asset)
    xyz = xyz[alpha > 95]
    im = cv2.imread(str(photo))
    h, w = im.shape[:2]
    focal = w/2 / np.tan(np.deg2rad(fov/2))
    K = np.array([[focal,0,(w-1)/2],[0,focal,(h-1)/2],[0,0,1.]])
    target, td = get_features(im)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5),dict(checks=64))
    refs = []
    for f in json.loads((cameras/"transforms.json").read_text())["frames"]:
        stem = Path(f["file_path"]).stem
        if not stem.startswith("train_") or stem.split("_")[1] not in sectors: continue
        points, desc = get_features(cv2.imread(str(cameras/f["file_path"])))
        if desc is None: continue
        matches = [m for m,n in matcher.knnMatch(td, desc, k=2) if m.distance < .79*n.distance]
        if len(matches) < 8: continue
        i = np.array([m.queryIdx for m in matches])
        j = np.array([m.trainIdx for m in matches])
        _, ok = cv2.findHomography(target[i],points[j],cv2.RANSAC,4)
        if ok is None: continue
        inlier = ok.ravel().astype(bool)
        refs.append((inlier.sum(),f,i[inlier],points[j[inlier]]))
    refs.sort(key=lambda r: -r[0])
    obs, world = [], []
    print("Reference matches", [(r[1]["file_path"], int(r[0])) for r in refs[:6]], flush=True)
    for count, f, i, uv in refs[:7]:
        if count < 7: continue
        idx, distance = surface_map(xyz, f)
        x,y = np.rint(uv).astype(int).T
        supported = distance[y,x] < 2.5
        obs.extend(i[supported])
        world.extend(xyz[idx[y[supported],x[supported]]])
    obs = np.asarray(obs, int)
    world = np.asarray(world, "f")
    if len(world) < 8:
        raise ValueError("Insufficient calibrated correspondences")
    cv2.setRNGSeed(2701)
    valid, r, t, inliers = cv2.solvePnPRansac(world, target[obs], K, None, iterationsCount=3000,
        reprojectionError=3.0, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not valid: raise ValueError("No PnP solution")
    keep = inliers.ravel()
    r,t=cv2.solvePnPRefineLM(world[keep],target[obs[keep]],K,None,r,t)
    reproj = cv2.projectPoints(world[keep],r,t,K,None)[0][:,0]
    err = np.linalg.norm(reproj-target[obs[keep]],axis=1)
    cam = (-cv2.Rodrigues(r)[0].T@t).ravel()
    report=dict(source=photo.name,inliers=len(keep),unique_features=len(np.unique(obs[keep])),
        hull_fraction=cv2.contourArea(cv2.convexHull(target[obs[keep]]))/(w*h),
        median_px=float(np.median(err)),p90_px=float(np.quantile(err,.9)),camera_center=cam.tolist(),
        K=K.tolist(),rvec=r.ravel().tolist(),tvec=t.ravel().tolist(),image_size=[w,h],
        matched_references=[(v[1]["file_path"],int(v[0])) for v in refs[:7]])
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k in ("source","inliers","unique_features","hull_fraction","median_px","camera_center")}),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["asset","cameras","photo","output"]: p.add_argument(key,type=Path)
    p.add_argument("--sectors",nargs="+",required=True)
    p.add_argument("--fov",type=float,default=86)
    register(**vars(p.parse_args()))
