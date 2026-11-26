from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import yaml

KSpaceType = Literal['path', 'surface', 'volume']
CalculationType = Literal['spectral', 'band']
BackendType = Literal['serial', 'mpi']

ColourScaleType = Literal['linear', 'sqrt', 'cbrt', 'log', 'exp']

# ====================
# Hamiltonain Configs
# ====================

@dataclass
class FiniteHamiltonianConfig:
    enabled: bool = False
    layers: int | None = None

    def validate(self) -> None:
        if self.enabled and (self.layers is None or self.layers < 1):
            raise ValueError(
                'hamiltonian.finite.layers must be a positive integer  '
                'when finite.enabled is true'
            )

@dataclass
class HamiltonianConfig:
    hr_file: Path
    nnkp_file: Path
    dtype: int = 64
    finite: FiniteHamiltonianConfig = field(
        default_factory=FiniteHamiltonianConfig
    )
    fermi_energy: float = 0

    def validate(self) -> None:
        if not str(self.hr_file):
            raise ValueError("hamiltonian.hr_file is required")
        if not str(self.nnkp_file):
            raise ValueError("hamiltonian.nnkp_file is required")
        if self.dtype not in (64,128):
            raise ValueError(
                f"Invalid complex datatype: {self.dtype}. It must be either 64 or 128."
            )
        self.finite.validate()

# ====================
# KStructure Configs
# ====================

@dataclass
class PathConfig:
    path: list[str]
    nps: int = 100
    def validate(self) -> None:
        if len(self.path) < 2:
            raise ValueError(
                "kspace.path.path must contain at least two points"
            )
        if self.nps < 1:
            raise ValueError("nps must be positive")
        

@dataclass
class SurfaceConfig:
    n1: int = 50
    n2: int = 50
    level: float = 0
    fixed_axis: int = 2
    centre: str | None = None
    width: float = 1.0

    def validate(self) -> None:
        if self.n1 < 1:
            raise ValueError("surface.n1 must be positive")        
        if self.n2 < 1:
            raise ValueError("surface.n2 must be positive")
        if self.fixed_axis not in (0,1,2):
            raise ValueError("surface.fixed_axis must be in (0, 1, 2)")
        if self.width < 0: 
            raise ValueError("surface.width must be positive")


@dataclass
class VolumeConfig:
    nk: list[int] = field(
        default_factory=lambda: [50, 50, 50]
    )

    def validate(self) -> None:
        if len(self.nk) != 3 or any(
            n < 1 for n in self.nk
        ):
            raise ValueError(
                "volume.nk must contain three positive integers"
            )


@dataclass
class KSpaceConfig:
    type: KSpaceType
    space_group: str
    path: PathConfig | None = None
    surface: SurfaceConfig | None = None
    volume: VolumeConfig | None = None

    def validate(self, finite_enabled: bool) -> None:
        if self.type == "path":
            if self.path is None:
                raise ValueError("kspace.path settings are required")
            self.path.validate()

        elif self.type == "surface":
            if self.surface is None:
                raise ValueError("kspace.surface settings are required")
            self.surface.validate()

        elif self.type == "volume":
            if self.volume is None:
                raise ValueError("kspace.volume settings are required")
            self.volume.validate()

        else:
            raise ValueError(f"Unsupported k-space type: {self.type!r}")

        if self.type == "volume" and finite_enabled is True:
            raise ValueError(
                f'k-space type {self.type} is not allowed with finite_enabled == True'
            )


# ====================
# Calcualtion Configs
# ====================


@dataclass
class OmegaConfig:
    mode: str = "levels"
    levels: list[float] = field(default_factory=list)
    lower: float | None = None
    upper: float | None = None
    steps: int | None = None

    def validate(self):
        if self.mode == "levels":
            if not self.levels:
                raise ValueError(
                    "omega.levels must contain at least one energy."
                )

        elif self.mode == "range":
            if self.lower is None or self.upper is None:
                raise ValueError(
                    "omega.lower and omega.upper are required "
                    "when mode='range'."
                )

            if self.upper < self.lower:
                raise ValueError(
                    "omega.upper must be greater than or equal "
                    "to omega.lower."
                )

            if self.steps is None or self.steps < 2:
                raise ValueError(
                    "omega.steps must be at least 2."
                )

        else:
            raise ValueError(
                "omega.mode must be 'levels' or 'range'."
            )

    def to_array(self):
        """Return the configured energies as a NumPy array."""

        self.validate()

        if self.mode == "levels":
            return np.asarray(self.levels, dtype=float)

        return np.linspace(
            start=cast(float, self.lower),
            stop=cast(float, self.upper),
            num=cast(int,self.steps),
        )

@dataclass
class SpectralConfig:
    omega: OmegaConfig = field(default_factory=OmegaConfig)
    eta: float = 0.01
    spin_projection: str | None = None
    layer_projection: int | None = None

    def validate(self, layers: int | None) -> None:

        self.omega.validate()
        
        if self.eta <= 0:
            raise ValueError("spectral.eta must be positive")
        
        if self.spin_projection not in (None, "0", "x", "y", "z"):
            raise ValueError(
                "spin_projection must be one of: null, '0', 'x', 'y', 'z'"
            )
        
        if self.layer_projection is not None:
            if self.layer_projection < 0:
                raise ValueError("layer_projection cannot be negative")
            if layers is not None and self.layer_projection >= layers:
                raise ValueError(
                    "layer_projection must be smaller than the layer count"
                )


@dataclass 
class BandPlotConfig:
    enabled: bool = True

    # plotting
    colour_by: str | None = None

    # Colour settings
    colour: str | None = None
    scale: ColourScaleType = 'linear'
    clim: tuple[float, float] | None = None

    # General
    export_cb: bool = False
    plot_ax: bool = True

    # Surface
    show_bz: bool = False
    arrow_spacing: int = 6
    arrow_scale: float = 2
    show_title: bool = False
    sym_points: list[str] | str = 'all'

    # Optional Calc
    project_dir: str = 'none'

    def validate(self) -> None:

        if self.colour_by is not None and self.colour_by.lower() not in ['s', 'l', 'j']:
            raise ValueError(
                'band.plot.colour_by must be None or in [\'s\', \'l\']'
            )


        if self.colour is not None:
            from matplotlib import colormaps as cmaps
            from matplotlib.colors import CSS4_COLORS as C
            if self.colour not in C and self.colour not in cmaps:
                raise ValueError(
                    f'band.plot.colour: {self.colour!r} is not a valid colour'
                    f'band.plot.colour must be None or in\n{C.keys()}')

        # TODO figure out how to validate the literal types

        if self.clim is not None and self.clim[0] >= self.clim[1]:
            raise ValueError("element 0 of band.plot.clim must be less than element 1")

        if self.arrow_spacing < 1:
            raise ValueError("band.plot.arrow_spacing must be greater that 0")

        if type(self.sym_points) is str and self.sym_points != 'all':
            raise ValueError('band.plot.sym_points must be list[str] or \'all\'') 

        if self.project_dir not in ['none', 'perpendicular', 'tangent']:
            raise ValueError(
                "band.plot.projection_dir must be either"
                " 'none', 'perpendicular', or, 'tangent'"
            )



@dataclass
class BandConfig:
    energy_max: float = 1
    energy_min: float = -1
    spin_projection: str | None = None
    mu: float = 0

    plot: BandPlotConfig = field(default_factory=BandPlotConfig)
    
    def validate(self) -> None:

        if self.energy_max <= self.energy_min:
            raise ValueError('band.energy_max must be larger than band.energy_min')

      
        if self.spin_projection not in (None, "0", "x", "y", "z", "all"):
            raise ValueError(
                "spin_projection must be one of: null, '0', 'x', 'y', 'z', 'all'"
            )

        self.plot.validate()

        

@dataclass
class CalculationConfig:
    type: CalculationType
    spectral: SpectralConfig | None = None
    band: BandConfig | None = None

    def validate(self, layers: int | None) -> None:
        if self.type == "spectral":
            if self.spectral is None:
                raise ValueError(
                    "calculation.spectral settings are required"
                )
            self.spectral.validate(layers)
        elif self.type == 'band':
            if self.band is None:
                raise ValueError(
                    "calculation.band settings are required"
                )
            self.band.validate()
        else:
            raise ValueError(
                f"Unsupported calculation type: {self.type!r}"
            )

# ====================
# Execution Configs
# ====================

@dataclass
class ExecutionConfig:
    backend: BackendType = "serial"
    ranks: int = 1
    chunk_size: int = 8
    memory_limit_gb: float | None = 16
    time_limit_hours: float | None = None

    def validate(self) -> None:
        if self.backend not in ("serial", "mpi"):
            raise ValueError(f"Unsupported backend: {self.backend!r}")
        if self.ranks < 1:
            raise ValueError("execution.ranks must be positive")
        if self.backend == "serial" and self.ranks != 1:
            raise ValueError("Serial execution requires ranks: 1")
        if self.chunk_size < 1:
            raise ValueError("execution.chunk_size must be positive")
        if self.memory_limit_gb is not None and self.memory_limit_gb <= 0:
            raise ValueError("memory_limit_gb must be positive")
        if self.time_limit_hours is not None and self.time_limit_hours <= 0:
            raise ValueError("time_limit_hours must be positive")

# ====================
# Output Configs
# ====================

@dataclass
class OutputConfig:
    directory: Path = Path("data/out")
    save_data: bool = True
    plot: bool = True
    format: str = "pdf"
    font: str = "Arial"
    font_size: float = 7
    fig_size: tuple[float, float] = (2, 1.5)

    def validate(self) -> None:

        if self.format.lower() not in {
            'pdf', 'png', 'jpg'
        }:
            raise ValueError

        if self.font_size <= 0:
            raise ValueError('output.font_size must be positive')

        for i in range(2):
            if self.fig_size[i] <= 0:
                raise ValueError(f'output.fig_size must be positive. A non-positive value was found at index {i}.')


# ====================
# Debug Configs
# ====================

@dataclass
class DebugConfig:
    enabled: bool = False
    log_level: str = "INFO"
    log_chunks: bool = True
    log_chunk_timing: bool = True
    limit_chunks: int | None = None

    def validate(self) -> None:
        if self.log_level.upper() not in {
            "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
        }:
            raise ValueError(f"Invalid log level: {self.log_level}")

        if self.limit_chunks is not None and self.limit_chunks < 1:
            raise ValueError("debug.limit_chunks must be positive")

        
@dataclass
class AppConfig:
    hamiltonian: HamiltonianConfig
    kspace: KSpaceConfig
    calculation: CalculationConfig
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)

    def validate(self) -> None:
        self.hamiltonian.validate()

        layers = (
            self.hamiltonian.finite.layers
            if self.hamiltonian.finite.enabled
            else None
        )

        self.kspace.validate(
            finite_enabled=self.hamiltonian.finite.enabled
        )
        self.calculation.validate(layers)
        self.execution.validate()
        self.output.validate()
        self.debug.validate()


def _build_config(raw: dict[str, Any]) -> AppConfig:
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
            hr_file=Path(h_raw["hr_file"]),
            nnkp_file=Path(h_raw["nnkp_file"]),
            dtype=h_raw["dtype"],
            finite=FiniteHamiltonianConfig(**finite_raw),
            fermi_energy=h_raw["fermi_energy"],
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

        config = AppConfig(
            hamiltonian=hamiltonian,
            kspace=kspace,
            calculation=calculation,
            execution=execution,
            output=output,
            debug=debug,
        )
        config.validate()
        return config

    except KeyError as exc:
        raise ValueError(
            f"Missing required configuration field: {exc}"
        ) from exc
    except TypeError as exc:
        raise ValueError(
            f"Invalid configuration fields or value types: {exc}"
        ) from exc


def load_config(filename: str | Path) -> AppConfig:
    """Load and validate a YAML configuration file."""
    filename = Path(filename)

    with filename.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)

    if not isinstance(raw, dict):
        raise TypeError("The configuration file must contain a YAML mapping")

    return _build_config(raw)