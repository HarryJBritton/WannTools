from dataclasses import dataclass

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

   