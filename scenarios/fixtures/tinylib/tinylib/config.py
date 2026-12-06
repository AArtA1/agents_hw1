"""Configuration loading for tinylib."""
import json
from pathlib import Path

DEFAULT_TIMEOUT = 30


def load_config(path):
    """Read a JSON config file and fill in default values."""
    data = json.loads(Path(path).read_text())
    data.setdefault("timeout", DEFAULT_TIMEOUT)
    if data["timeout"] <= 0:
        raise ValueError("timeout must be positive")
    return data
