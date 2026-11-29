"""Stage registered Taj training views in the released coordinate frame."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData
import pycolmap

from experiments.reconstruction.clock_surface_splats import camera_project


def stage(source, masks, ply, region, output):
    crop = json.loads(region.read_text())
    basis = np.asarray(crop['basis_rows'])
    align = np.eye(4)
    align[:3,:3] = basis
    align[:3,3] = -basis @ crop['origin'] - [0,0,crop['min'][2]]
    vertices = PlyData.read(ply)['vertex']
    xyz = np.column_stack([vertices[k] for k in 'xyz'])
    model = pycolmap.Reconstruction(source/'sparse/0')
    (output/'images').mkdir(parents=True,exist_ok=True)
    (output/'masks').mkdir(exist_ok=True)
    frames = []
    for im in sorted(model.images.values(), key=lambda im:im.name):
        if not im.name.startswith('train_') or not im.has_pose:
            continue
        cam = model.cameras[im.camera_id]
        view = np.eye(4)
        view[:3] = im.cam_from_world().matrix()
        pose = align @ np.linalg.inv(view) @ np.diag([1,-1,-1,1])
        photo = Image.open(source/'images'/im.name).convert('RGB')
        photo.thumbnail((1280,1280), Image.Resampling.LANCZOS)
        w,h = photo.size
        k = np.diag([w/cam.width,h/cam.height,1]) @ cam.calibration_matrix()
        name = Path(im.name).with_suffix('.png').name
        f = dict(file_path='images/'+name,mask_path='masks/'+name,transform_matrix=pose.tolist(),
                 w=w,h=h,fl_x=k[0,0],fl_y=k[1,1],cx=k[0,2],cy=k[1,2])
        if cam.model_name in ('RADIAL','SIMPLE_RADIAL'):
            f['k1'] = float(cam.params[3])
            if cam.model_name == 'RADIAL':
                f['k2'] = float(cam.params[4])
        elif cam.model_name not in ('PINHOLE','SIMPLE_PINHOLE'):
            raise ValueError(cam.model_name)
        mask_path = masks/'masks'/name
        if mask_path.exists():
            alpha = np.asarray(Image.open(mask_path).convert('L').resize((w,h),Image.Resampling.NEAREST))
        else:
            # Limit supervision on new views to pixels backed by projected geometry.
            x,y,z,_ = camera_project(xyz,f)
            inside = (z>0)&(x>=0)&(x<w-1)&(y>=0)&(y<h-1)
            alpha = np.zeros((h,w),np.uint8)
            alpha[y[inside].astype(int),x[inside].astype(int)]=255
            alpha = cv2.morphologyEx(alpha,cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
        rgb = np.asarray(photo).copy()
        rgb[alpha<128]=0
        Image.fromarray(rgb).save(output/f['file_path'])
        Image.fromarray(alpha).save(output/f['mask_path'])
        frames.append(f)
    (output/'transforms.json').write_text(json.dumps(dict(camera_model='OPENCV',frames=frames)))
    print('Staged',len(frames),'training photos',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['source','masks','ply','region','output']:
        parser.add_argument(key,type=Path)
    stage(**vars(parser.parse_args()))
