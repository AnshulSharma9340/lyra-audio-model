"""YAML config loader with `defaults:` composition.

Supports a lightweight Hydra-style `defaults:` list at the top of a file. Each
listed file is loaded relative to the current file and merged (deep) into the
final config, with later entries overriding earlier ones. The file's own keys
override everything in `defaults:`.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml


class Config(dict):
    """Dict subclass with attribute access and deep-copy convenience."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def copy(self) -> "Config":
        return Config(copy.deepcopy(dict(self)))


def _deep_merge(base: dict, override: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v) if isinstance(v, (dict, list)) else v
    return out


def merge_configs(*configs: Mapping) -> Config:
    result: dict = {}
    for cfg in configs:
        result = _deep_merge(result, cfg)
    return Config(result)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    defaults = raw.pop("defaults", []) or []
    merged: dict = {}
    for entry in defaults:
        dep_path = (path.parent / entry).resolve()
        merged = _deep_merge(merged, load_config(dep_path))
    merged = _deep_merge(merged, raw)
    return Config(merged)
