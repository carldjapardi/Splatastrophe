"""Local Trevi thumbnail pilot using gsplat 1.5.3's CUDA 2DGS renderer."""
import base64
import csv
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization_2dgs
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

rng = np.random.default_rng(63)
torch.manual_seed(63)
torch.set_num_threads(2)

def cuda(x):
    return torch.tensor(x, dtype=torch.float32, device='cuda')

def camera(row):
    w, h = row['image_size']
    stride = max(1, min(w // 96, h // 96))
    image = Image.open(io.BytesIO(base64.b64decode(row['thumbnail_url'].split(',')[1]))).convert('RGB')
    assert image.size == (math.ceil(w / stride), math.ceil(h / stride))
    fx, fy, cx, cy = row['intrinsics']
    # Source and rasterizer use pixel-center coordinates. Striding selects sample 0, s, 2s, ...
    K = [[fx / stride, 0, (cx - .5) / stride + .5], [0, fy / stride, (cy - .5) / stride + .5], [0, 0, 1]]
    pose = np.eye(4)
    pose[:3] = np.reshape(row['pose'], (3, 4))
    return row['image_name'], cuda(np.linalg.inv(pose))[None], cuda(K)[None], cuda(np.asarray(image) / 255)

b = json.load(open('nbv.json'))
s = {r['filename']:r['split'] for r in csv.DictReader(open('trevi.tsv'), delimiter='\t')}
for split in ('train', 'test'):
    assert all(s[c['image_name']] == split for c in b[split]['cameras'])
rows = sorted(b['train']['cameras'], key=lambda r:r['image_name'])
rows = [r for i, r in enumerate(rows) if i % 10 != 9]
training_rows = [rows[i] for i in sorted(rng.choice(len(rows), 240, replace=False))]
train = [camera(c) for c in training_rows]
test = [camera(c) for c in sorted(b['test']['cameras'], key=lambda r:r['image_name'])]
assert len(test) == 19 and not {x[0] for x in train} & {x[0] for x in test}
Path('train-names.txt').write_text('\n'.join(c[0] for c in train)+'\n')
p = PlyData.read('nbv.ply')['vertex']
points = np.stack([p[k] for k in 'xyz'], axis=1)
rgb = np.stack([p[k] for k in ('red','green','blue')], axis=1) / 255
low, high = np.quantile(points, [.001, .999], axis=0)
eligible = np.flatnonzero(np.all((points >= low) & (points <= high), axis=1))
sel = rng.choice(eligible, 64000, replace=False)
xyz = points[sel]
dist, idx = cKDTree(xyz).query(xyz, k=10)
neigh = xyz[idx] - xyz[idx].mean(1, keepdims=True)
_, eig = np.linalg.eigh(neigh.transpose(0, 2, 1) @ neigh)
R = eig[:, :, [2,1,0]].copy()
R[:,:,2] = np.cross(R[:,:,0], R[:,:,1])
q = Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]]
param = {k:torch.nn.Parameter(cuda(v)) for k,v in {
    'means':xyz, 'quats':q, 'logscale':np.log(np.clip(dist[:,4], .008, .35))[:,None].repeat(2,axis=1),
    'opacity':np.full(len(xyz), -.6), 'color':torch.logit(torch.tensor(rgb[sel]),eps=.005).numpy()}.items()}
rates = dict(means=.0008,quats=.001,logscale=.005,opacity=.015,color=.015)
opt = torch.optim.Adam([dict(params=[v],lr=rates[k]) for k,v in param.items()], eps=1e-15)

def render(c):
    _, view, K, ref = c
    h,w = ref.shape[:2]
    scale = param['logscale'].exp()
    return rasterization_2dgs(param['means'], F.normalize(param['quats'], dim=1),
        F.pad(scale, (0,1),value=1.), param['opacity'].sigmoid(), param['color'].sigmoid()[None],
        view, K, w, h, render_mode='RGB+ED', distloss=True)

@torch.no_grad()
def evaluate(label):
    scores = {}
    panel = Image.new('RGB', (3*220, 7*145), '#172026')
    for i,c in enumerate(test):
        rendered = render(c)[0][0,:,:,:3].clamp(0,1)
        mse = (rendered-c[-1]).square().mean().item()
        scores[c[0]] = -10*math.log10(mse)
        im = Image.fromarray((rendered.cpu().numpy()*255).astype('uint8'))
        im.thumbnail((215,122))
        xy=(i%3*220, i//3*145)
        panel.paste(im,xy)
        ImageDraw.Draw(panel).text((xy[0],xy[1]+122),f'{c[0].split("_")[0]}   {scores[c[0]]:.2f} dB',fill='white')
    panel.save(f'{label}-heldout.jpg',quality=91)
    return {'mean_psnr':np.mean(list(scores.values())), 'per_image_psnr':scores}

def export():
    v={k:t.detach().cpu().numpy() for k,t in param.items()}
    s=v['logscale']
    q=v['quats']/np.linalg.norm(v['quats'],axis=1)[:,None]
    color=(torch.sigmoid(torch.tensor(v['color'])).numpy()-.5)/.28209479177387814
    columns=[*v['means'].T,*color.T,v['opacity'],*s.T, s.min(axis=1)+np.log(.015),*q.T]
    names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
    arr=np.empty(len(s),dtype=[(n,'<f4') for n in names])
    for n,x in zip(names,columns): arr[n]=x
    PlyData([PlyElement.describe(arr,'vertex')]).write('trevi-thumbnail-2dgs-browser.ply')
    np.savez('trevi-thumbnail-2dgs.npz',**v)

if __name__=='__main__':
    start=time.perf_counter()
    history={'initial':evaluate('initial')}
    order=[]
    for step in range(1,2401):
        if not order: order=rng.permutation(len(train)).tolist()
        c=train[order.pop()]
        col,alpha,norm,surf,dist,_,_=render(c)
        loss=(col[0,:,:,:3]-c[-1]).abs().mean()
        if step>400:
            nd=(1-(norm*surf).sum(-1)).clamp(0,2)
            loss=loss+.015*nd.mean()+.001*dist.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for p in param.values(): p.grad.nan_to_num_(nan=0.,posinf=0.,neginf=0.)
        opt.step()
        if step%400==0:
            print(step,float(loss),round(time.perf_counter()-start,1),flush=True)
    export()
    history['trained']=evaluate('trained')
    history.update(seconds=time.perf_counter()-start, gpu=torch.cuda.get_device_name(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),count=len(xyz),steps=2400,train_views=len(train),test_views=len(test))
    Path('results.json').write_text(json.dumps(history,indent=2))
    print(history['initial']['mean_psnr'],history['trained']['mean_psnr'],flush=True)
