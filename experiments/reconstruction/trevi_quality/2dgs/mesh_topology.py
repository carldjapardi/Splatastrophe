import json
import numpy as np
from plyfile import PlyData
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

mesh=PlyData.read('trevi-depth-mesh.ply')
f=np.stack(mesh['face']['vertex_indices'])
edges=np.sort(f[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
edges,counts=np.unique(edges,axis=0,return_counts=True)
n=len(mesh['vertex'])
adj=coo_matrix((np.ones(len(edges)),edges.T),shape=(n,n))
components,labels=connected_components(adj,directed=False)
largest=int(np.bincount(labels[f[:,0]]).max())
result=dict(vertices=n,triangles=len(f),components=int(components),largest_component_triangles=largest,
    boundary_edges=int((counts==1).sum()),nonmanifold_edges=int((counts>2).sum()),unique_edges=len(edges))
open('mesh-topology.json','w').write(json.dumps(result,indent=2)+'\n')
print(result)
