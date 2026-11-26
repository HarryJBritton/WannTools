import logging
from pathlib import Path
from venv import logger

import numpy as np

logger = logging.getLogger(__name__)


class WannHam:

    def __init__(
        self,
        seedname: str,
        directory: Path,
        dtype,
        fermi_energy: float | None = None,
        ):

        self.seedname: str = seedname

        if directory.exists() and directory.is_dir():
            self.directory: Path = directory
        else:
            raise ValueError(
                "directory path provided is not valid"
            )

        self.dtype=dtype

        self.load_hr()
        self.load_nnkp()
        if fermi_energy is None:
            self.load_outcar()
        else:
            self.fermi_energy = fermi_energy

    def load_hr(self):

        abs_path: Path = self.directory /  f"{self.seedname}_hr.dat"
        if not abs_path.exists():
            raise Exception(f'hr file at {abs_path} does not exist')
        else:
            logger.debug(f"Starting to load hr file: {abs_path}")

        with open(abs_path) as f:
            f.readline() # read meta data
            self.nb = int(f.readline())
            self.nr = int(f.readline())

            deg_lines = int(np.ceil(self.nr / 15.0))
            self.ndeg = np.zeros(self.nr, dtype=int)
            for il in range(deg_lines):
                ndeg_line = list(f.readline().split())
                for jl in range(len(ndeg_line)):
                    self.ndeg[15 * il + jl] = ndeg_line[jl]

            self.rvec = np.zeros((self.nr,3), dtype=float)
            self.hr = np.zeros((self.nr, self.nb, self.nb), dtype=self.dtype)

            for ir in range(self.nr):
                for _ia in range(self.nb):
                    for _ib in range(self.nb):
                        row_data = f.readline().split()
                        self.rvec[ir, :] = row_data[:3]
                        self.hr[ir, int(row_data[3]) - 1,int(row_data[4]) - 1] = (
                            float(row_data[5]) + 1j * float(row_data[6])
                        )

    def load_nnkp(self):
        abs_path: Path = self.directory /  f"{self.seedname}.nnkp"
        if not abs_path.exists():
            raise Exception(f'nnkp file at {abs_path} does not exist')
        else:
            logger.debug(f"Starting to load nnkp file: {abs_path}")

        lvec = np.zeros((3,3), dtype=float)
        
        with open(abs_path) as f:
    
            while True: # Problematic
    
                line = f.readline()
    
                if not line:
                    raise ValueError('No real lattice found')
    
                if 'begin real_lattice' in line.strip():
                    lvec[0,:] = f.readline().split()
                    lvec[1,:] = f.readline().split()
                    lvec[2,:] = f.readline().split()
                    break

        self.lvec = lvec

    def load_outcar(self):
        abs_path: Path = self.directory /  f"{self.seedname}.outcar"
        if not abs_path.exists():
            raise Exception(f'outcar file at {abs_path} does not exist')
        else:
            logger.debug(f"Starting to load outcar file: {abs_path}")
        
        with abs_path.open("r", encoding="utf-8", errors="replace") as f:

            for _, line in enumerate(f, start=1):

                if "Fermi energy:" in line:
                    self.fermi_energy = float(line.strip().split(":")[-1])
                
                    line = f.readline()
                

                        

    def ft(self, k):
        original_shape = k.shape
        flat_length = np.prod(original_shape[:-1])

        flat_k = k.reshape((flat_length,3))

        phase = np.einsum('ki, rj, ji -> kr', flat_k, self.rvec,  self.lvec, optimize=True)

        exp = np.exp(-1j * phase)

        flat_hk = np.einsum('rab, kr, r -> kab', self.hr, exp, 1 / self.ndeg, optimize=True)

        return flat_hk.reshape(original_shape[:-1] + (self.nb, self.nb,))

    def to_finite(self, layers = 5, axes = 2):

        r_plane = self.rvec[:, :2]

        u, idx = np.unique(r_plane, axis=0, return_inverse=True)

        new_hr = np.zeros((u.shape[0], self.nb * layers, self.nb * layers), dtype=self.dtype)
        new_rvec = np.hstack((u, np.zeros((u.shape[0], 1))))

        new_ndeg = np.zeros(u.shape[0])

        for ri in range(len(idx)):
            hr_idx = idx[ri]

            z = self.rvec[ri][2]

            if z < layers and z > -layers:
                new_hr[hr_idx, :, :] += np.kron(
                    np.eye(layers,k=int(z)),
                    self.hr[ri, :, :] 
                )
            
            if z == 0:
                new_ndeg[hr_idx] = self.ndeg[ri]

            
        
        self.nb = self.nb * layers
        self.nr = new_rvec.shape[0]
        self.rvec = new_rvec
        self.ndeg = new_ndeg

        self.hr = new_hr

