from pathlib import Path

import yaml


def load_config(filename: str | Path) -> dict:
    """Load and validate a YAML configuration file."""
    filename = Path(filename)

    with filename.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)

    if not isinstance(raw, dict):
        raise TypeError("The configuration file must contain a YAML mapping")

    return raw
