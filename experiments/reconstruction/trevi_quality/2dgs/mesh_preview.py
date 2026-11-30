"""Flat-shaded mesh inspection, no photographic texture or rasterizer smoothing."""
import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData

m=PlyData.read('trevi-depth-mesh.ply')
v=np.stack([m['vertex'][a] for a in 'xyz'],axis=1)
f=np.stack(m['face']['vertex_indices'])
tri=v[f]
normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-9)
light=np.array([-.4,-.65,-.65])
shade=(48+166*np.abs(normal@light)).clip(0,255).astype(int)
panel=Image.new('RGB',(960,270),'#161b20')
for i,(angle,title) in enumerate([(0,'Fountain-facing'),(55,'Oblique, 55 degrees'),(180,'Reverse, 180 degrees')]):
    a=np.deg2rad(angle)
    right=np.array([np.cos(a),0,-np.sin(a)])
    forward=np.array([np.sin(a),0,np.cos(a)])
    target=np.array([0,-.1,8.5])
    local=v-target
    uv=np.stack([160+(local@right)*18,135+local[:,1]*18],axis=1).astype(int)
    depth=(local@forward)[f].mean(1)
    tile=Image.new('RGB',(320,244),'#161b20')
    draw=ImageDraw.Draw(tile)
    for j in np.argsort(depth)[::-1]:
        g=int(shade[j])
        draw.polygon([tuple(z) for z in uv[f[j]]],fill=(g,g,g))
    panel.paste(tile,(i*320,0))
    ImageDraw.Draw(panel).text((i*320+12,248),title,fill='white')
panel.save('mesh-preview.png')
