"""Configuration loading utilities.

The config is a plain nested dict loaded from YAML. A small ``Config`` wrapper
adds attribute/dotted access and convenience helpers, while still behaving like
a dict for serialization.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dict subclass with attribute access and dotted ``get`` lookups."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        """Lookup a nested value via a dotted path, e.g. ``"train.lr"``."""
        node: Any = self
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def load_config(path: str | Path) -> Config:
    """Load a YAML config file into a :class:`Config`.

    If ``path`` is relative and not found in the current working directory, it is
    resolved against the project root so scripts work from any CWD.
    """
    path = Path(path)
    if not path.exists():
        from .utils.paths import resolve_path

        resolved = resolve_path(path)
        if resolved.exists():
            path = resolved
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raw = {}
    cfg = _wrap(raw)
    cfg["_config_path"] = str(path)
    return cfg


def to_plain_dict(cfg: Any) -> Any:
    """Recursively convert a :class:`Config` back into plain dict/list."""
    if isinstance(cfg, dict):
        return {k: to_plain_dict(v) for k, v in cfg.items() if k != "_config_path"}
    if isinstance(cfg, list):
        return [to_plain_dict(v) for v in cfg]
    return cfg


def deep_update(base: dict, overrides: dict) -> dict:
    """Recursively merge ``overrides`` into a copy of ``base``."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return _wrap(result) if isinstance(result, dict) else result
