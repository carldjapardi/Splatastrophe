import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('crop', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    crop = json.loads(args.crop.read_text())
    basis = np.asarray(crop['basis_rows'])
    if not np.allclose(basis @ basis.T, np.eye(3)) or np.linalg.det(basis) < .999:
        raise ValueError('The crop basis must be orthonormal and right-handed')
    align = np.eye(4)
    align[:3, :3] = basis
    align[:3, 3] = -basis @ crop['origin'] - [0, 0, crop['min'][2]]

    result = json.loads((args.data / 'transforms.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for frame in result['frames']:
        frame['transform_matrix'] = (align @ np.asarray(frame['transform_matrix'])).tolist()
        name = Path(frame['file_path'])
        link = args.output / name
        link.parent.mkdir(exist_ok=True, parents=True)
        if not link.is_symlink():
            original = (args.data / name).resolve()
            if not original.is_file():
                raise FileNotFoundError(original)
            os.symlink(original, link)
    (args.output / 'transforms.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
