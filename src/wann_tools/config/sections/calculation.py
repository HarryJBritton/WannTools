from dataclasses import dataclass, field
from typing import Literal

CalculationType = Literal['spectral', 'band']

ColourScaleType = Literal['linear', 'sqrt', 'cbrt', 'log', 'exp']


# ====================
# Calcualtion Configs
# ====================


@dataclass
class OmegaConfig:
    mode: str = "levels"
    levels: list[float] | None = None
    lower: float | None = None
    upper: float | None = None
    steps: int | None = None

    def validate(self):
        if self.mode == "levels":
            if self.levels is None or len(self.levels) == 0:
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


@dataclass
class SpectralConfig:
    omega: OmegaConfig = field(default_factory=OmegaConfig)
    eta: float = 0.01
    spin_projection: str = "0"
    layer_projection: int | None = None

    def validate(self, layers: int | None) -> None:

        self.omega.validate()
        
        if self.eta <= 0:
            raise ValueError("spectral.eta must be positive")
        
        if self.spin_projection not in ( "0", "x", "y", "z"):
            raise ValueError(
                "spin_projection must be one of: '0', 'x', 'y', 'z'"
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
