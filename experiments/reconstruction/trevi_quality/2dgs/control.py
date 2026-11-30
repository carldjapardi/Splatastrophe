"""Matched pilot controls, with the same fixed capacity, sampling order and initial XY basis."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from skimage.metrics import structural_similarity

import pilot as p

name=sys.argv[1]
assert name in ('3dgs','2dgs-rgb')
if name=='3dgs':
    third=torch.nn.Parameter(p.param['logscale'][:,:1].detach()+math.log(.1))
    p.opt.add_param_group(dict(params=[third],lr=p.rates['logscale']))
    def render(c):
        _,view,K,ref=c
        h,w=ref.shape[:2]
        rgb,_,_=rasterization(p.param['means'], p.F.normalize(p.param['quats'],dim=1),
            torch.cat((p.param['logscale'],third),1).exp(),p.param['opacity'].sigmoid(),
            p.param['color'].sigmoid(),view,K,w,h,packed=False)
        return rgb
else:
    def render(c): return p.render(c)[0][:,:,:,:3]

@torch.no_grad()
def evaluate():
    psnr,ssim={},{}
    for c in p.test:
        pred=render(c)[0].clamp(0,1)
        psnr[c[0]]=-10*math.log10((pred-c[-1]).square().mean().item())
        ssim[c[0]]=float(structural_similarity(c[-1].cpu().numpy(),pred.cpu().numpy(),channel_axis=-1,data_range=1.))
    return dict(mean_psnr=float(np.mean(list(psnr.values()))),mean_ssim=float(np.mean(list(ssim.values()))),per_image_psnr=psnr,per_image_ssim=ssim)

start=time.perf_counter()
result={'initial':evaluate()}
order=[]
for step in range(1,2401):
    if not order: order=p.rng.permutation(len(p.train)).tolist()
    c=p.train[order.pop()]
    loss=(render(c)[0]-c[-1]).abs().mean()
    p.opt.zero_grad(set_to_none=True)
    loss.backward()
    for v in p.param.values(): v.grad.nan_to_num_(nan=0.,posinf=0.,neginf=0.)
    if name=='3dgs': third.grad.nan_to_num_(nan=0.,posinf=0.,neginf=0.)
    p.opt.step()
checkpoint={k:t.detach().cpu().numpy() for k,t in p.param.items()}
if name=='3dgs': checkpoint['third_logscale']=third.detach().cpu().numpy()
np.savez(f'{name}-checkpoint.npz', **checkpoint)
result['trained']=evaluate()
result['seconds']=time.perf_counter()-start
result['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
Path(f'{name}-control.json').write_text(json.dumps(result,indent=2))
print(name,result['trained']['mean_psnr'],result['trained']['mean_ssim'],flush=True)
