from dataclasses import dataclass, field
from pathlib import Path

# ====================
# Hamiltonain Configs
# ====================

@dataclass
class FiniteHamiltonianConfig:
    enabled: bool = False
    layers: int = 1

    def validate(self) -> None:
        if self.enabled and (self.layers is None or self.layers < 1):
            raise ValueError(
                'hamiltonian.finite.layers must be a positive integer  '
                'when finite.enabled is true',
            )

@dataclass
class HamiltonianConfig:
    seedname: str
    directory: Path
    dtype: int = 64
    finite: FiniteHamiltonianConfig = field(
        default_factory=FiniteHamiltonianConfig,
    )
    fermi_energy: float | None = None

    def validate(self) -> None:
        if not str(self.seedname):
            raise ValueError("hamiltonian.seedname is required")
        if not str(self.directory):
            raise ValueError("hamiltonian.directory is required")
        if self.dtype not in (64,128):
            raise ValueError(
                f"Invalid complex datatype: {self.dtype}. It must be either 64 or 128.",
            )
        self.finite.validate()
