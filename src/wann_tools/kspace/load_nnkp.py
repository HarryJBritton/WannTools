from pathlib import Path

import numpy as np


def load_nnkp(seedname: str, directory: Path):
    abs_path = directory / f"{seedname}.nnkp"
    if not abs_path.exists():
        raise Exception(f'nnkp file at {abs_path} does not exist')

    bvec = np.zeros((3,3), dtype=float)

    with open(abs_path) as f:

        while True: # Problematic

            line = f.readline()

            if not line:
                raise ValueError('No reciprocal lattice found')

            if 'begin recip_lattice' in line.strip():
                bvec[0,:] = f.readline().split()
                bvec[1,:] = f.readline().split()
                bvec[2,:] = f.readline().split()
                break
                
    return bvec