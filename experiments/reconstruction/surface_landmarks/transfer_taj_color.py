"""Transfer locally learned photo colors to the fixed infilled Taj surface."""
import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


def transfer(surface, fit, output):
    original = PlyData.read(surface)['vertex'].data.copy()
    fitted = PlyData.read(fit)['vertex'].data
    def columns(rows, keys):
        return np.column_stack([rows[k] for k in keys])
    xyz = columns(original,'xyz')
    colors = [f'f_dc_{i}' for i in range(3)]
    base = columns(original,colors)
    distance, ids = cKDTree(columns(fitted,'xyz')).query(xyz,k=4,workers=2)
    weights = 1/(distance+.001)**2
    trained = (columns(fitted,colors)[ids]*weights[:,:,None]).sum(axis=1)/weights.sum(axis=1)[:,None]
    weight = .82*np.clip(1-distance[:,0]/.025,0,1)
    normal_z = 1-2*(original['rot_1']**2+original['rot_2']**2)
    weight[(xyz[:,2]<.20)&(abs(normal_z)>.8)] *= .12
    rgb = base + weight[:,None]*(trained-base)
    for i,key in enumerate(colors):
        original[key] = rgb[:,i]
    PlyData([PlyElement.describe(original,'vertex')]).write(output)
    print('Samples with learned color:',np.count_nonzero(weight>0), 'of',len(original))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['surface','fit','output']:
        parser.add_argument(name,type=Path)
    transfer(**vars(parser.parse_args()))
