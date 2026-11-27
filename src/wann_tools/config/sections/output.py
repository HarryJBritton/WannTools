from dataclasses import dataclass
from pathlib import Path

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
            'pdf', 'png', 'jpg',
        }:
            raise ValueError

        if self.font_size <= 0:
            raise ValueError('output.font_size must be positive')

        for i in range(2):
            if self.fig_size[i] <= 0:
                msg = (
                    'output.fig_size must be positive.'
                    f' A non-positive value was found at index {i}.'
                )
                raise ValueError(msg)
