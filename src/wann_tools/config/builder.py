from pathlib import Path
from typing import Any

from .sections import (
    BandConfig,
    BandPlotConfig,
    CalculationConfig,
    DebugConfig,
    ExecutionConfig,
    FiniteHamiltonianConfig,
    HamiltonianConfig,
    KSpaceConfig,
    OmegaConfig,
    OutputConfig,
    PathConfig,
    SpectralConfig,
    SurfaceConfig,
    VolumeConfig,
)


def build_sections(raw: dict[str, Any]) -> dict:
    """Convert parsed YAML dictionaries into typed config objects."""
    try:
        h_raw = raw["hamiltonian"]
        finite_raw = h_raw.get("finite", {})

        k_raw = raw["kspace"]
        c_raw = raw["calculation"]
        spectral_raw = c_raw.get('spectral', {})
        band_raw = c_raw.get('band', {})
        e_raw = raw.get("execution", {})
        o_raw = raw.get("output", {})

        hamiltonian = HamiltonianConfig(
            seedname=h_raw["seedname"],
            directory=Path(h_raw["directory"]),
            dtype=h_raw["dtype"],
            finite=FiniteHamiltonianConfig(**finite_raw),
            fermi_energy=h_raw.get("fermi_energy", None),
        )

        path = (
            PathConfig(**k_raw["path"])
            if "path" in k_raw else None
        )
        surface = (
            SurfaceConfig(**k_raw["surface"])
            if "surface" in k_raw else None
        )
        volume = (
            VolumeConfig(**k_raw["volume"])
            if "volume" in k_raw else None
        )
        kspace = KSpaceConfig(
            type=k_raw["type"],
            space_group=k_raw.get("space_group", '160'),
            path=path,
            surface=surface,
            volume=volume,
        )

        spectral = (
            SpectralConfig(
                omega=OmegaConfig(**spectral_raw['omega']),
                eta=spectral_raw.get('eta', 0.01),
                spin_projection=spectral_raw.get("spin_projection"),
                layer_projection=spectral_raw.get("layer_projection"),

            )
            if "spectral" in c_raw
            else None
        )


        band = (
            BandConfig(
                energy_min=band_raw.get('energy_min'),
                energy_max=band_raw.get('energy_max'),
                spin_projection=band_raw.get('spin_projection', None),
                mu=band_raw.get('mu', 0),
                plot=BandPlotConfig(**band_raw['plot']),
            )
            if 'band' in c_raw
            else None
        )
        calculation = CalculationConfig(
            type=c_raw["type"],
            spectral=spectral,
            band=band,
        )

        execution = ExecutionConfig(**e_raw)
        if "directory" in o_raw:
            o_raw["directory"] = Path(o_raw["directory"])
        output = OutputConfig(**o_raw)

        debug = DebugConfig(**raw.get("debug", {}))

        #TODO make each calculation handle it's own output / plotting


        return {
            "hamiltonian": hamiltonian,
            "kspace": kspace,
            "calculation": calculation,
            "execution": execution,
            "output": output,
            "debug": debug,
        }

    except KeyError as exc:
        raise ValueError(
            f"Missing required configuration field: {exc}",
        ) from exc
    except TypeError as exc:
        raise ValueError(
            f"Invalid configuration fields or value types: {exc}",
        ) from exc

