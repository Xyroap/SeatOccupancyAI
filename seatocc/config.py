"""Configuration and path helpers."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import yaml


def project_root() -> Path:
    """Return the SeatOccupancyAI root (the folder containing configs/project.yaml)."""
    here = Path(__file__).resolve().parent.parent
    if (here / "configs" / "project.yaml").exists():
        return here
    cwd = Path.cwd()
    for p in [cwd, *cwd.parents]:
        if (p / "configs" / "project.yaml").exists():
            return p
    raise FileNotFoundError("configs/project.yaml not found")


def resolve(rel: str | os.PathLike) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else project_root() / p


def load_config(name: str = "configs/project.yaml") -> dict:
    with open(resolve(name)) as f:
        return yaml.safe_load(f)


def load_json(rel):
    with open(resolve(rel)) as f:
        return json.load(f)


def save_json(obj, rel, indent=2):
    p = resolve(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=indent, default=_json_default)
    return p


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
