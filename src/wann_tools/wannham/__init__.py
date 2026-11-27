import numpy as np

from wann_tools.config import AppConfig

from .wannham import WannHam

__all__ = ['WannHam']

def build_hamiltonian(config: AppConfig):
    """Construct the Hamiltonian described by the config."""

    data_types = {'64': np.complex64,
                  '128': np.complex128}


    ham = WannHam(
        seedname=config.hamiltonian.seedname,
        directory=config.hamiltonian.directory,
        dtype=data_types[str(config.hamiltonian.dtype)],
        fermi_energy=config.hamiltonian.fermi_energy,
    )

    finite = config.hamiltonian.finite
    if finite.enabled:
        ham.to_finite(layers=finite.layers) # type: ignore

    return ham
