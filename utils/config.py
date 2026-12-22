"""YAML configuration with environment expansion and command-line overrides."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


class Config(dict):
    """A dict whose nested keys are also attributes: ``cfg.vision.num_frames``."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(f"config has no key '{key}'") from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config({k: _wrap(v) for k, v in value.items()})
    return value


def _expand_env(text: str) -> str:
    def replace(m: re.Match) -> str:
        value = os.environ.get(m[1]) or m[2]
        if value is None:
            raise ValueError(f"config uses ${{{m[1]}}} but that environment variable is not set")
        return value

    # Comments may mention ${...} as documentation; leave them alone.
    return "\n".join(
        line if line.lstrip().startswith("#") else _ENV.sub(replace, line) for line in text.splitlines()
    )


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a YAML file and apply ``section.key=value`` overrides (values are parsed as YAML)."""
    path = Path(path)
    if not path.exists():
        path = resolve_path(path)
    cfg = _wrap(yaml.safe_load(_expand_env(path.read_text())))
    for item in overrides or []:
        dotted, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like section.key=value, got '{item}'")
        *parents, leaf = dotted.split(".")
        node = cfg
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key '{dotted}'")
        node[leaf] = _wrap(yaml.safe_load(raw))
    if cfg.run_mode not in ("pretrained", "architecture"):
        raise ValueError(f"run_mode must be 'pretrained' or 'architecture', got '{cfg.run_mode}'")
    return cfg
