"""Table-level aggregation: people per table = number of OCCUPIED seats assigned to that table.

Seats keep their own state machine; a table is only an aggregation layer. Seat -> table assignment lives in the
seat map as `table_id` on each seat (a human must verify it). Known limit: one seat = at most one person, so a
table's count is capped by its number of seats; people standing at a table are NOT counted.
"""
from __future__ import annotations
import pandas as pd


def seat_to_table(seatmap_seats: dict) -> dict:
    m = {k: v.get("table_id") for k, v in seatmap_seats.items() if v.get("type") == "seat"}
    missing = [k for k, v in m.items() if not v]
    if missing:
        raise ValueError(f"seats without table_id: {missing}")
    return m


def table_counts(states: pd.DataFrame, s2t: dict) -> pd.DataFrame:
    """states: columns frame_idx, seat_id, occupied(bool). Returns frame_idx, table_id, occupied, capacity."""
    d = states[states.seat_id.isin(s2t)].copy(); d["table_id"] = d.seat_id.map(s2t)
    cap = pd.Series(s2t).value_counts()
    out = d.groupby(["frame_idx", "table_id"]).occupied.sum().astype(int).reset_index()
    out["capacity"] = out.table_id.map(cap)
    assert (out.occupied <= out.capacity).all()
    return out


def count_errors(pred: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Per (frame, table) people-count error. Both: frame_idx, table_id, occupied."""
    m = pred.merge(truth, on=["frame_idx", "table_id"], suffixes=("_p", "_t"))
    e = (m.occupied_p - m.occupied_t)
    return {"n": len(m), "exact": float((e == 0).mean()), "mae": float(e.abs().mean()), "bias": float(e.mean()),
            "free_table_acc": float(((m.occupied_p == 0) == (m.occupied_t == 0)).mean())}
