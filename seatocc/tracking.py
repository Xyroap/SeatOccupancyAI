"""Minimal person tracker + 'settled' test, used to keep passers-by out of the table counts.

A person is SETTLED at time t when their track spans at least `dwell_s` seconds (PTS clock) and, over the last `dwell_s`
seconds, the hip anchor moved no more than `max_move_h` box-heights (extent of the movement, not path length).
Physical reasoning for the defaults (declared before looking at any test clip): an adult walks ~1.4 m/s, about 0.8
body-heights per second, so a walker moves ~0.8 box-heights in 1 s; a seated person eating or gesturing moves well below
0.25. Limits: occlusion can split a track (a seated person then needs `dwell_s` again to be counted); a person standing
still inside a zone (a waiter taking an order) is settled and IS counted; time-lapse clips inflate walking speed.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .detection import frame_boxes


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def track_boxes(det: pd.DataFrame, frames, times, min_conf=0.25, hip_frac=0.65, iou_thr=0.3, max_gap_s=1.0) -> pd.DataFrame:
    """Greedy IoU association frame to frame. Returns one row per kept box: frame_idx, track_id, x1..y2, conf, hip_x, hip_y, h."""
    times = np.asarray(times, float); active = {}; nid = 0; rows = []
    for f in frames:
        boxes = frame_boxes(det, f, min_conf); t = times[f]
        active = {k: v for k, v in active.items() if t - v["t"] <= max_gap_s}
        def pred(v):  # constant-velocity prediction, so a walker crossing a seated person keeps its own identity
            return v["box"] + v["vel"] * (t - v["t"])
        pairs = sorted(((_iou(pred(v), b[:4]), k, j) for k, v in active.items() for j, b in enumerate(boxes)), reverse=True)
        used_t, used_b, assign = set(), set(), {}
        for s, k, j in pairs:
            if s < iou_thr: break
            if k in used_t or j in used_b: continue
            used_t.add(k); used_b.add(j); assign[j] = k
        for j, b in enumerate(boxes):
            if j not in assign: assign[j] = nid; nid += 1
            k = assign[j]; old = active.get(k)
            vel = np.zeros(4) if old is None or t <= old["t"] else (0.5 * old["vel"] + 0.5 * (b[:4] - old["box"]) / (t - old["t"]))
            active[k] = {"box": np.asarray(b[:4], float), "t": t, "vel": vel}
            rows.append({"frame_idx": f, "track_id": k, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "conf": b[4],
                         "hip_x": (b[0] + b[2]) / 2, "hip_y": b[1] + hip_frac * (b[3] - b[1]), "h": b[3] - b[1]})
    return pd.DataFrame(rows, columns=["frame_idx", "track_id", "x1", "y1", "x2", "y2", "conf", "hip_x", "hip_y", "h"])


def mark_settled(tr: pd.DataFrame, times, dwell_s=1.0, max_move_h=0.25) -> pd.DataFrame:
    """Adds a boolean column `settled` (see module docstring)."""
    times = np.asarray(times, float); tr = tr.copy(); tr["settled"] = False
    for _, g in tr.groupby("track_id"):
        t = times[g.frame_idx.values]; hx, hy, h = g.hip_x.values, g.hip_y.values, g.h.values; out = np.zeros(len(g), bool)
        for i in range(len(g)):
            if t[i] - t[0] < dwell_s * 0.999: continue
            w = (t >= t[i] - dwell_s) & (t <= t[i])
            ext = np.hypot(hx[w].max() - hx[w].min(), hy[w].max() - hy[w].min())
            out[i] = ext <= max_move_h * np.median(h[w])
        tr.loc[g.index, "settled"] = out
    return tr
