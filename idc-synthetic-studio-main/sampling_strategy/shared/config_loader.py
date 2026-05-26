"""
utils/config_loader.py — config.yaml read/write helpers.

Public API:
  load_config(config_path)         -> dict   (env vars expanded)
  save_config(cfg, config_path)    -> None   (writes yaml preserving key order)
  update_config(updates, config_path) -> dict  (merge updates and re-save)
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_ENV_VAR_RE = re.compile(r"\$\{(\w+)\}")


def _expand_env_vars(obj):
    """Recursively replace ${VAR} placeholders in string values."""
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(v) for v in obj]
    if isinstance(obj, str):
        def _replace(m):
            return os.environ.get(m.group(1), m.group(0))
        return _ENV_VAR_RE.sub(_replace, obj)
    return obj


def load_config(config_path: Path) -> dict:
    """Load config.yaml and expand ${ENV_VAR} placeholders."""
    with open(config_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _expand_env_vars(raw)


def save_config(cfg: dict, config_path: Path) -> None:
    """Write cfg back to config_path as YAML (key order preserved)."""
    with open(config_path, "w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh, default_flow_style=False, allow_unicode=True, sort_keys=False)
    logger.debug("Config saved to %s", config_path)


def update_config(updates: dict, config_path: Path) -> dict:
    """
    Read config.yaml, deep-merge updates into it, save it back, and return
    the merged dict.  Nested dicts are merged (not replaced); lists and
    scalars are replaced.
    """
    with open(config_path, "r", encoding="utf-8") as fh:
        current = yaml.safe_load(fh) or {}

    def _merge(base, patch):
        if isinstance(base, dict) and isinstance(patch, dict):
            result = dict(base)
            for k, v in patch.items():
                result[k] = _merge(base.get(k), v)
            return result
        return patch

    merged = _merge(current, updates)
    save_config(merged, config_path)
    return merged
