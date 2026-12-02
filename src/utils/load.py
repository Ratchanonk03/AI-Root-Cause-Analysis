"""Load configuration files."""

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML document containing a mapping.

    Args:
        path (Path): YAML file to read.

    Returns:
        dict[str, Any]: Parsed configuration.

    Raises:
        OSError: The file cannot be read.
        yaml.YAMLError: The file contains invalid YAML.
        ValueError: The document is not a mapping with string keys.
    """
    with path.open(encoding="utf-8") as config_file:
        settings = yaml.safe_load(config_file)

    if not isinstance(settings, dict):
        raise ValueError("YAML configuration must be a mapping.")
    if any(not isinstance(key, str) for key in settings):
        raise ValueError("YAML configuration keys must be strings.")

    return settings
