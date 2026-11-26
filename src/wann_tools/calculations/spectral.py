import logging
import time
from typing import cast

import matplotlib.pyplot as plt
import numpy as np

from wann_tools.calculations.base import ResourceEstimate
from wann_tools.config import AppConfig
from wann_tools.config.sections import OmegaConfig, SpectralConfig
from wann_tools.context import CalculationContext

from .base import Calculation
from .registry import register_calculation

logger = logging.getLogger(__name__)

@register_calculation
class SpectralCalculation(Calculation):
    name = 'spectral'

    def validate(self, config: AppConfig, context) -> None:
        ...
    
    def estimate_resources(
        self,
        config: AppConfig,
        context: CalculationContext
    ) -> ResourceEstimate:

        settings = config.calculation.spectral

        if settings is None:
            raise ValueError(
                'Spectral settings are required for spectral calculation.'
            )

        n_kpoints = context.total_kpoints
        n_bands = context.hamiltonian_dimension
        chunk_size = config.execution.chunk_size

        omega = self.get_omega(settings.omega)
        n_energies = len(omega)

        dtype = np.dtype(context.hamiltonian_dtype)
        matrix_bytes = n_bands * n_bands * dtype.itemsize

        matrix_working_bytes = (
            3 * min(chunk_size, n_kpoints) * matrix_bytes
        )

        eigenvalue_bytes = (
            min(chunk_size, n_kpoints) * n_bands * 8
        )

        output_bytes = (
            min(chunk_size, n_kpoints) * n_energies * 8
        )

        fixed_bytes = context.hamiltonian_storage_bytes

        working_bytes = (
            matrix_working_bytes
            + eigenvalue_bytes
            + output_bytes
        )

        subtotal = fixed_bytes + working_bytes
        peak_bytes = int(subtotal * (1.0 + 0.20))


        return ResourceEstimate(
            peak_memory_bytes_per_worker=peak_bytes,
            total_work_items=n_kpoints,
            fixed_memory_bytes_per_worker=fixed_bytes,
            working_memory_bytes_per_worker=working_bytes,
            overhead_margin=0.20,
            assumptions=[
                "Fixed Hamiltonian storage is measured from numerical arrays.",
                "Working memory is estimated from chunk dimensions.",
                "A 20% margin is applied for runtime overhead and uncertainty.",
            ],
        )

    def run(self, config: AppConfig, context, executor):
        settings = cast(SpectralConfig, config.calculation.spectral)

        # Flatten the k-grid while preserving its original shape.
        k_grid = context.kpoints.k
        original_shape = k_grid.shape[:-1]
        flat_k = k_grid.reshape(-1, 3)

        nk = len(flat_k)
        chunk_size = config.execution.chunk_size
        n_chunks = (nk + chunk_size - 1) // chunk_size

        # Optional debug limit for quick smoke tests.
        if (
            config.debug.enabled
            and config.debug.limit_chunks is not None
        ):
            n_chunks = min(n_chunks, config.debug.limit_chunks)
            logger.warning(
                "Debug chunk limit active: processing %d chunks; "
                "results will be incomplete if chunks were skipped.",
                n_chunks,
            )

        omega = self.get_omega(settings.omega)

        def worker(chunk_id):
            start = chunk_id * chunk_size
            stop = min(start + chunk_size, nk)

            if config.debug.enabled and config.debug.log_chunks:
                logger.debug(
                    "[rank %s] Starting chunk %d/%d, k-points [%d:%d]",
                    getattr(executor, "rank", 0),
                    chunk_id + 1,
                    n_chunks,
                    start,
                    stop,
                )

            t0 = time.perf_counter()

            # Transform only this chunk of k-points.
            hk = context.hamiltonian.ft(flat_k[start:stop])

            nl = (
                config.hamiltonian.finite.layers
                if config.hamiltonian.finite.enabled
                else 1
            )

            chunk_result = spectral(
                hk=hk,
                omega=omega + context.hamiltonian.fermi_energy,
                sproj=settings.spin_projection,
                lproj=settings.layer_projection,
                nl=nl,
                eta=settings.eta,
            )

            if (
                config.debug.enabled
                and config.debug.log_chunk_timing
            ):
                logger.debug(
                    "[rank %s] Finished chunk %d/%d in %.3f s",
                    getattr(executor, "rank", 0),
                    chunk_id + 1,
                    n_chunks,
                    time.perf_counter() - t0,
                )

            return chunk_result

        # This is where the executor actually distributes the work.
        chunk_results = executor.map_chunks(worker, n_chunks)

        # MPIExecutor returns the complete list only on rank 0.
        if getattr(executor, "rank", 0) != 0:
            return 0

        if not chunk_results:
            raise RuntimeError("No spectral chunks were computed")

        # Reassemble results in k-point order.
        flat_result = np.concatenate(chunk_results, axis=0)

        # A limited debug run intentionally has fewer k-points.
        if flat_result.shape[0] != nk:
            logger.warning(
                "Partial result: computed %d of %d k-points",
                flat_result.shape[0],
                nk,
            )
            return 0

        result = flat_result.reshape(
            original_shape + (len(omega),)
        )

        self._write_outputs(config, context, result, omega)
        return 0

    def get_omega(self, settings: OmegaConfig):

        if settings.mode == "levels":
            return np.asarray(settings.levels)
        elif settings.mode =="range":
            return np.linspace(
                cast(float, settings.upper),
                cast(float, settings.lower),
                cast(int, settings.steps),
            )
        else: 
            raise ValueError("Invalid mode for calculation.spectral.omega.mode")

    def _write_outputs(self, config, context, result, omega):
        output_dir = config.output.directory
        output_dir.mkdir(parents=True, exist_ok=True)

        if config.output.save_data:
            np.save(output_dir / "spectral.npy", result)
            np.save(output_dir / "energies.npy", omega)

        if config.output.plot:
            if config.kspace.type == 'surface':
                self._plot_surface(config, context.kpoints, result)

            if config.kspace.type == 'path':
                self._plot_path(config, context.kpoints, result, omega)


    @staticmethod
    def _plot_surface(config, kspace, result):
        logging.getLogger("matplotlib").setLevel(logging.WARNING)

        if config.calculation.spectral.spin_projection == '0':
            cmap= 'bone'
            vmin= 0
            vmax= result.max()
        else:
            cmap= 'bwr'
            vmin= -np.abs(result).max()
            vmax= np.abs(result).max()

        fig, ax = plt.subplots()
        mesh = ax.pcolormesh(
            kspace.k[:, :, 0],
            kspace.k[:, :, 1],
            result[:, :, 0],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading="auto",
        )
        ax.set_aspect("equal")
        fig.colorbar(mesh, ax=ax, label="Spectral function")

        fig.savefig(
            config.output.directory / "surface_spec.pdf",
            bbox_inches="tight",
        )
        plt.close(fig)


    @staticmethod
    def _plot_path(config: AppConfig, kspace, result, omega):
        logging.getLogger("matplotlib").setLevel(logging.WARNING)

        k, o = np.meshgrid(kspace.length, omega, indexing='ij')

        settings = cast(SpectralConfig, config.calculation.spectral)

        fig, ax = plt.subplots(figsize=(10,8))

        if settings.spin_projection == '0':
            cmap= 'bone'
            vmin= 0
            vmax= result.max()
        else:
            cmap= 'bwr'
            vmin= -0.5
            vmax= 0.5

        mesh = ax.pcolormesh(
            k,
            o,
            result[:, :],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading="auto",
        )
        ax.set_ylabel('Energy (meV)')
        ax.set_xlabel(r'$k_x$ ($\AA^{-1}$)')
        fig.colorbar(mesh, ax=ax, label="Spectral function")

        fig.savefig(
            config.output.directory / "path_spec.png",
            bbox_inches="tight",
        )
        plt.close(fig)




def spectral(hk, omega, sproj=None, eta=0.05, lproj=None, nl=1):

    pauli = {
            '0': np.array([[1,0],[0,1]], dtype=np.complex64),
            'x': np.array([[0,1],[1,0]], dtype=np.complex64),
            'y': np.array([[0,-1j],[1j,0]], dtype=np.complex64),
            'z': np.array([[1,0],[0,-1]], dtype=np.complex64),
        }

    k_shape = hk.shape[:-2]
    nkp = np.prod(k_shape)
    nb = hk.shape[-1]
    no = nb // (2 * nl)

    # print(f'{nb} bands across {nl} layers\nwith {no} orbitals and {2} spins.')


    flat_hk = hk.reshape((nkp,nb,nb))

    # Spin projection
    if sproj is None:
        ps = np.eye(2)
    elif sproj not in pauli:
        raise Exception(
            f'spin projection {sproj} is not a Pauli matrix.\nMust be in {pauli.keys()}'
        )
    else:
        ps = pauli[sproj]

    # TODO orbital projection
    po = np.eye(no)

    # Layer projection
    if lproj is None:
        pl = np.eye(nl)
    elif lproj not in range(nl):
        raise Exception(
            'layer projection onto layer {lproj} is not valid for {nl} layer system'
        )
    else:
        pl = np.zeros((nl, nl))
        pl[lproj, lproj] = 1


    total_proj = np.kron(pl, np.kron(po, ps))

    e, v = np.linalg.eigh(flat_hk)

    flat_a = np.zeros((nkp, len(omega)))
    for ik in range(nkp):

        g = 1/(1j*eta + omega[None,:] - e[ik, :,None])

        flat_a[ik,:] = -1 / np.pi * np.imag(np.einsum(
            'iw, ai, ab, bi -> w',
            g,
            v[ik].conj(),
            total_proj,
            v[ik],
            optimize=True
        ))
        
    return flat_a.reshape(k_shape+(len(omega),))





