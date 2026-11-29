"""Export synchronized Test 1 ground and relative roof displacement for the viewer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


def export(source, output):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != '23aa8b27d951053aa631d57c245e504d37495a2b971d94030aa9350e6cf1ddaf':
        raise ValueError('Expected the published synchronized Test 1 file')
    with source.open(encoding='latin-1') as stream:
        names, units = next(stream).split(), next(stream).split()
        indices = [names.index(n) for n in ['Index', 'Acc_ShakeTable','Disp_Shake_Table','DTOP']]
        if [units[i] for i in indices] != ['-','g','mm','mm']:
            raise ValueError('Unexpected motion channel units')
        rows = np.loadtxt(stream,usecols=indices)
    rows = rows[np.isfinite(rows).all(axis=1)]
    if np.any(np.diff(rows[:,0]) != 1):
        raise ValueError('Non-contiguous synchronized record')
    samples = resample_poly(rows[:,1:], 1, 16, axis=0, padtype='line')
    record = dict(source='https://zenodo.org/records/11578', sourceSha256=digest,
                  authors='Tondelli, Petry, Peloso and Beyer (2014)', test=1, sampleRate=64,
                  license='CC BY-SA 4.0', licenseUrl='https://creativecommons.org/licenses/by-sa/4.0/',
                  adaptation='Three synchronized channels filtered and downsampled from 1024 Hz to 64 Hz.',
                  channels=['tableAccelerationG','tableDisplacementMm','relativeRoofDisplacementMm'],
                  samples=np.round(samples,5).tolist())
    output.write_text(json.dumps(record,separators=(',',':'))+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    export(args.source,args.output)
