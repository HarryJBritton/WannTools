from dataclasses import dataclass, field
from pathlib import Path

from .builder import build_sections
from .loader import load_config
from .sections import (
    CalculationConfig,
    DebugConfig,
    ExecutionConfig,
    HamiltonianConfig,
    KSpaceConfig,
    OutputConfig,
)


@dataclass(init=False)
class AppConfig:
    hamiltonian: HamiltonianConfig
    kspace: KSpaceConfig
    calculation: CalculationConfig
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)

    
    def __init__(self, filename: str | Path):

        # 1. Load YAML
        raw = load_config(filename)

        # 2. Build individual configuration sections
        sections = build_sections(raw)

        # 3. Assign configuration objects
        self.hamiltonian = sections["hamiltonian"]
        self.kspace = sections["kspace"]
        self.calculation = sections["calculation"]
        self.execution = sections["execution"]
        self.output = sections["output"]
        self.debug = sections["debug"]

        # 4. Validate complete configuration
        self.validate()
        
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

