"""People-per-table from table ZONES (primary mode for cafes/restaurants).

count(table, frame) = number of person boxes whose hip anchor (hip_frac of box height) lies inside the table zone polygon.
Seats are optional; no seat polygons are needed. Then `smooth_counts` makes the reported count stable in time:
  - it RISES to the minimum raw count seen during the last `confirm_s` seconds,
  - it FALLS to the maximum raw count seen during the last `release_s` seconds.
Known limits: a standing person whose hip is inside the zone (waiter, passer-by) is counted; a person hidden by another
object is missed; zones must be drawn so people at neighbouring tables do not fall inside (perspective!).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from shapely.geometry import Point
from .detection import frame_boxes


def table_zone_counts(det: pd.DataFrame, zones: dict, frames, min_conf=0.25, hip_frac=0.65, max_aspect=None) -> pd.DataFrame:
    """max_aspect: posture cue. A box taller than max_aspect x its width is a standing/walking body and is NOT counted
    (seated people, even when the table hides the legs, are much less tall than wide-ish: ~1.0-1.9 vs ~3.1 standing in the pilot clip).
    Caveat: depends on camera angle and on how much of the body is visible; None disables the cue."""
    rows = []
    for f in frames:
        pts = [Point((x1 + x2) / 2, y1 + hip_frac * (y2 - y1)) for x1, y1, x2, y2, c in frame_boxes(det, f, min_conf)
               if max_aspect is None or (y2 - y1) <= max_aspect * max(x2 - x1, 1e-6)]
        for tid, poly in zones.items():
            rows.append({"frame_idx": f, "table_id": tid, "count": sum(poly.contains(p) for p in pts)})
    return pd.DataFrame(rows)


def table_zone_counts_still(tr: pd.DataFrame, zones: dict, frames) -> pd.DataFrame:
    """Like table_zone_counts, but a person counts only if SETTLED (see seatocc.tracking). `tr` = mark_settled(track_boxes(...)).
    Adds `passing` = people whose hip is inside the zone but who are not settled (walking through / just arrived)."""
    rows = []
    for f in frames:
        g = tr[tr.frame_idx == f]; pts = [(Point(r.hip_x, r.hip_y), r.settled) for r in g.itertuples()]
        for tid, poly in zones.items():
            inz = [st for p, st in pts if poly.contains(p)]
            rows.append({"frame_idx": f, "table_id": tid, "count": int(sum(inz)), "passing": int(len(inz) - sum(inz))})
    return pd.DataFrame(rows)


def smooth_counts(t, raw, confirm_s=0.5, release_s=2.0):
    """t: strictly increasing seconds, raw: int counts. Returns stable integer counts."""
    t = np.asarray(t, float); raw = np.asarray(raw, int); assert len(t) == len(raw) and (np.diff(t) > 0).all()
    out = np.empty(len(raw), int); cur = int(raw[0])
    for i in range(len(raw)):
        w_up = raw[(t >= t[i] - confirm_s) & (t <= t[i])]; w_dn = raw[(t >= t[i] - release_s) & (t <= t[i])]
        if t[i] - t[0] >= confirm_s and w_up.min() > cur: cur = int(w_up.min())
        if t[i] - t[0] >= release_s and w_dn.max() < cur: cur = int(w_dn.max())
        out[i] = cur
    return out
