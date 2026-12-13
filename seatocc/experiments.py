"""Experiment bookkeeping: non-overwriting run folders and an append-only ledger."""
from __future__ import annotations

import datetime as _dt
import json

import pandas as pd

from .config import resolve, save_json

LEDGER = "outputs/experiments/experiment_ledger.csv"


def new_run(exp_id: str, config: dict, kind: str) -> "Run":
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = resolve(f"outputs/experiments/{exp_id}/{stamp}")
    d.mkdir(parents=True, exist_ok=False)
    save_json({"exp_id": exp_id, "kind": kind, "created": stamp, **config}, d / "config.json")
    (resolve(f"outputs/experiments/{exp_id}") / "LATEST").write_text(stamp)
    return Run(exp_id, stamp, d, kind)


def latest_run_dir(exp_id: str):
    base = resolve(f"outputs/experiments/{exp_id}")
    return base / (base / "LATEST").read_text().strip()


class Run:
    def __init__(self, exp_id, stamp, path, kind):
        self.exp_id, self.stamp, self.path, self.kind = exp_id, stamp, path, kind

    def save_metrics(self, metrics: dict, name="metrics.json"):
        return save_json(metrics, self.path / name)

    def log(self, status: str, headline: str, notes: str = ""):
        """Append one row to the experiment ledger (never rewrites old rows)."""
        p = resolve(LEDGER)
        p.parent.mkdir(parents=True, exist_ok=True)
        row = pd.DataFrame([{"exp_id": self.exp_id, "run": self.stamp, "kind": self.kind, "status": status,
                             "headline": headline, "notes": notes, "path": str(self.path.relative_to(resolve('.')))}])
        row.to_csv(p, mode="a", header=not p.exists(), index=False)
        return row
