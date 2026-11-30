"""TSDF fusion of actual trained 2DGS median depth at construction cameras only."""
import json
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from scipy.ndimage import minimum_filter
from skimage.measure import marching_cubes
from skimage.metrics import structural_similarity

import pilot as p

data = np.load('trevi-thumbnail-2dgs.npz')
for name, value in p.param.items():
    value.data.copy_(p.cuda(data[name]))

voxel = .10
truncation = .30
lower = np.array([-8, -5, 3.5])
shape = (161, 91, 101)
grid = np.indices(shape, dtype=np.float32).reshape(3,-1).T * voxel + lower.astype('float32')
total = np.zeros(len(grid),dtype='float32')
observations = np.zeros(len(grid),dtype='uint16')
with torch.no_grad():
    evals = []
    for c in p.test:
        pred = p.render(c)[0][0,:,:,:3].clamp(0,1).cpu().numpy()
        ref = c[-1].cpu().numpy()
        evals.append(structural_similarity(ref,pred,data_range=1.,channel_axis=-1))
    for c in p.train[::3]:
        _,alpha,_,_,_,z,_ = p.render(c)
        depth=z[0,:,:,0].cpu().numpy()
        good=(alpha[0,:,:,0].cpu().numpy()>.70) & (depth>0)
        view=c[1][0].cpu().numpy()
        K=c[2][0].cpu().numpy()
        cam=grid @ view[:3,:3].T + view[:3,3]
        d=cam[:,2]
        x=np.floor(K[0,0]*cam[:,0]/np.maximum(d,.01)+K[0,2]).astype('int32')
        y=np.floor(K[1,1]*cam[:,1]/np.maximum(d,.01)+K[1,2]).astype('int32')
        idx=np.flatnonzero((d>.1)&(x>=0)&(y>=0)&(x<depth.shape[1])&(y<depth.shape[0]))
        idx=idx[good[y[idx],x[idx]]]
        sdf=depth[y[idx],x[idx]]-d[idx]
        valid=np.abs(sdf)<=truncation
        idx=idx[valid]
        total[idx]+=sdf[valid]/truncation
        observations[idx]+=1

volume=(total/np.maximum(observations,1)).reshape(shape)
# Marching cubes accepts a vertex mask. Require a multi-view band in the whole neighborhood.
known=minimum_filter((observations.reshape(shape)>=3).astype('uint8'),2,mode='constant').astype(bool)
verts, faces, _, _=marching_cubes(volume,0,spacing=(voxel,)*3,mask=known,allow_degenerate=False)
verts+=lower
assert len(faces)>0 and np.all(np.isfinite(verts))
vertices=np.empty(len(verts),dtype=[(a,'f4') for a in 'xyz'])
for i,a in enumerate('xyz'): vertices[a]=verts[:,i]
triangles=np.empty(len(faces),dtype=[('vertex_indices','i4',(3,))])
triangles['vertex_indices']=faces
PlyData([PlyElement.describe(vertices,'vertex'),PlyElement.describe(triangles,'face')]).write('trevi-depth-mesh.ply')
stats=dict(cameras=len(p.train[::3]),grid_shape=shape,grid_origin=lower.tolist(),voxel_size=voxel,truncation=truncation,
       masked_vertices=int(known.sum()),mesh_vertices=len(verts),mesh_triangles=len(faces),mean_heldout_ssim=float(np.mean(evals)),
       per_image_heldout_ssim={c[0]:float(s) for c,s in zip(p.test,evals)})
Path('mesh-eval.json').write_text(json.dumps(stats,indent=2))
print(stats)
