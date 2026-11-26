from dataclasses import dataclass, field
from typing import Literal

KSpaceType = Literal['path', 'surface', 'volume']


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
    width: float | None = None

    def validate(self) -> None:
        if self.n1 < 1:
            raise ValueError("surface.n1 must be positive")        
        if self.n2 < 1:
            raise ValueError("surface.n2 must be positive")
        if self.fixed_axis not in (0,1,2):
            raise ValueError("surface.fixed_axis must be in (0, 1, 2)")
        if self.width is not None and self.width < 0: 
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
    space_group: str =  '160'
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
