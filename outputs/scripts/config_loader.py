#!/usr/bin/env python3
"""Load and merge Touchline pipeline configuration with reproducibility hashing."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "touchline.config.json"


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a new merged dictionary without mutating inputs."""
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        elif value is not None:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: Path | None = None) -> tuple[dict[str, Any], str]:
    """Load touchline.config.json and return (config_dict, sha256_hex)."""
    target = Path(path).resolve() if path else DEFAULT_CONFIG_PATH
    if not target.is_file():
        raise FileNotFoundError(f"Touchline config file not found: {target}")
    raw = target.read_bytes()
    config = json.loads(raw.decode("utf-8"))
    if not isinstance(config, dict) or config.get("schema") != "touchline-config-1.0":
        raise ValueError(f"Unsupported config schema in {target}")
    return config, hashlib.sha256(raw).hexdigest()
