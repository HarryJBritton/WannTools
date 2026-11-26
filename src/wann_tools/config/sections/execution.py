from dataclasses import dataclass
from typing import Literal

BackendType = Literal['serial', 'mpi']

# ====================
# Execution Configs
# ====================

@dataclass
class ExecutionConfig:
    backend: BackendType = "serial"
    ranks: int = 1
    chunk_size: int = 8
    memory_limit_gb: float | None = None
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
