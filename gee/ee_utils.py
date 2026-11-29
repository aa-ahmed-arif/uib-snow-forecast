"""Earth Engine helpers: load project config and initialise the EE session.

No analysis logic lives here — just configuration loading and `ee.Initialize`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Repo root is the parent of the directory holding this file (gee/).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the project configuration from ``config.yaml``.

    Parameters
    ----------
    path:
        Optional path to a YAML config file. Defaults to ``config.yaml`` at the
        repository root.

    Returns
    -------
    dict
        Parsed configuration mapping.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    """
    cfg_path = Path(path) if path is not None else _DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {cfg_path} did not parse to a mapping.")
    return cfg


def init_ee(cfg: dict[str, Any]) -> None:
    """Initialise Earth Engine for the configured Cloud project.

    Assumes the user has already run ``earthengine authenticate`` once. Uses the
    Python API only, per project rules.

    Parameters
    ----------
    cfg:
        Configuration mapping; must contain the ``gee_project`` key.

    Raises
    ------
    KeyError
        If ``gee_project`` is missing from ``cfg``.
    """
    import ee  # imported lazily so config loading doesn't require EE installed

    project = cfg["gee_project"]
    ee.Initialize(project=project)
