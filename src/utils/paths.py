"""Project root and configuration path resolution."""

from pathlib import Path
from typing import Any, Dict
import yaml


def get_project_root() -> Path:
    """Return the repository root directory regardless of current working directory."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load a YAML configuration file, defaulting to configs/hybrid_pipeline.yaml."""
    root = get_project_root()
    target = config_path if config_path is not None else root / "configs" / "hybrid_pipeline.yaml"
    with open(target, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
