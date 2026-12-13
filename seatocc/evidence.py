"""Phase 5: seat-evidence rules that address the BASE-001/002 failure modes.

Failure modes observed so far
  pilot       : false positives - a neighbour's body/head overlaps the seat polygon.
  restaurant  : misses - person boxes cut by tables/occlusion, so the hip point falls just outside the polygon.

Ideas implemented here
  soft_hip     : hip point within `tau` (in box heights) of the polygon instead of strictly inside.
  one-to-one   : each person box may explain at most ONE seat (Hungarian assignment on hip distance),
                 so a neighbour's box cannot also fill the next seat.
  learned      : small logistic regression on scale-free seat-level features.
All distances are normalised by box height so they do not depend on image resolution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely.geometry import Point, box as shp_box
from scipy.optimize import linear_sum_assignment

from .detection import frame_boxes

FEATURES = ["hip_dist_min", "ios_max", "iob_max", "iou_max", "conf_best", "log_size_ratio", "n_overlap", "assigned"]
INF_COST = 1e6


def pair_table(det: pd.DataFrame, seatmap, frames, min_conf=0.25, hip_frac=0.65) -> pd.DataFrame:
    """One row per (frame, seat, box) for every box, with scale-free geometry."""
    rows = []
    for f in frames:
        for bi, b in enumerate(frame_boxes(det, f, min_conf)):
            x1, y1, x2, y2, c = b
            h = max(y2 - y1, 1e-6); bp = shp_box(x1, y1, x2, y2); hip = Point((x1 + x2) / 2, y1 + hip_frac * h)
            for sid, poly in seatmap.polys.items():
                inter = poly.intersection(bp).area
                rows.append({"frame_idx": f, "seat_id": sid, "box": bi, "conf": c,
                             "hip_dist": poly.distance(hip) / h,
                             "iou": inter / (poly.area + bp.area - inter + 1e-9),
                             "ios": inter / (poly.area + 1e-9), "iob": inter / (bp.area + 1e-9),
                             "size_ratio": bp.area / (poly.area + 1e-9)})
    return pd.DataFrame(rows)


def assign_one_to_one(pairs: pd.DataFrame, seat_ids, tau: float) -> set:
    """Per frame: assign each box to at most one seat minimising hip distance (only pairs with hip_dist<=tau).
    Returns the set of (frame_idx, seat_id) that received a box."""
    out = set()
    if pairs.empty:
        return out
    for f, g in pairs[pairs.seat_id.isin(seat_ids)].groupby("frame_idx"):
        boxes = sorted(g.box.unique()); seats = list(seat_ids)
        cost = np.full((len(boxes), len(seats)), INF_COST)
        bi = {b: i for i, b in enumerate(boxes)}; si = {s: j for j, s in enumerate(seats)}
        for r in g.itertuples():
            if r.hip_dist <= tau:
                cost[bi[r.box], si[r.seat_id]] = r.hip_dist
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < INF_COST:
                out.add((f, seats[j]))
    return out


def seat_rows(pairs: pd.DataFrame, frames, seat_ids, assigned: set | None = None) -> pd.DataFrame:
    """Seat-level aggregate features for every (frame, seat), including seats with no candidate box."""
    idx = pd.MultiIndex.from_product([sorted(frames), list(seat_ids)], names=["frame_idx", "seat_id"])
    base = pd.DataFrame(index=idx).reset_index()
    if pairs.empty:
        agg = pd.DataFrame(columns=["frame_idx", "seat_id"])
    else:
        p = pairs.copy(); p["overlap"] = p.iou > 0
        best = p.sort_values("hip_dist").groupby(["frame_idx", "seat_id"]).first()
        agg = pd.DataFrame({"hip_dist_min": best.hip_dist, "conf_best": best.conf,
                            "log_size_ratio": np.log(best.size_ratio.clip(1e-3, 1e3)),
                            "ios_max": p.groupby(["frame_idx", "seat_id"]).ios.max(),
                            "iob_max": p.groupby(["frame_idx", "seat_id"]).iob.max(),
                            "iou_max": p.groupby(["frame_idx", "seat_id"]).iou.max(),
                            "n_overlap": p.groupby(["frame_idx", "seat_id"]).overlap.sum()}).reset_index()
    out = base.merge(agg, on=["frame_idx", "seat_id"], how="left")
    fill = {"hip_dist_min": 2.0, "conf_best": 0.0, "log_size_ratio": -3.0, "ios_max": 0.0, "iob_max": 0.0, "iou_max": 0.0, "n_overlap": 0}
    for k, v in fill.items():
        if k not in out:
            out[k] = v
    out = out.fillna(fill)
    out["hip_dist_min"] = out.hip_dist_min.clip(upper=2.0)
    out["assigned"] = [float((f, s) in assigned) if assigned is not None else 0.0 for f, s in zip(out.frame_idx, out.seat_id)]
    return out


def predict_rules(rows: pd.DataFrame, pairs: pd.DataFrame, seat_ids_only, tau: float, assign: bool) -> pd.Series:
    """soft-hip rule; with assign=True seats (not controls) must win a one-to-one assignment.
    Controls never compete (they are hard negatives and get the plain soft rule)."""
    soft = rows.hip_dist_min <= tau
    if not assign:
        return soft
    asg = assign_one_to_one(pairs, seat_ids_only, tau)
    is_seat = rows.seat_id.isin(seat_ids_only)
    got = pd.Series([(f, s) in asg for f, s in zip(rows.frame_idx, rows.seat_id)], index=rows.index)
    return np.where(is_seat, got, soft)
