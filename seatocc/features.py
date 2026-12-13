"""Spatial features describing the relation between a person box and a seat polygon."""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely.geometry import Point, box as shp_box

from .detection import frame_boxes


def box_seat_features(poly, b) -> dict:
    """Geometry of one person box b=(x1,y1,x2,y2,...) w.r.t. one seat polygon."""
    x1, y1, x2, y2 = b[:4]
    bp = shp_box(x1, y1, x2, y2)
    inter = poly.intersection(bp).area
    w, h = x2 - x1, y2 - y1
    return {
        "iou": inter / (poly.area + bp.area - inter + 1e-9),
        "ios": inter / (poly.area + 1e-9),            # fraction of SEAT covered by the box
        "iob": inter / (bp.area + 1e-9),              # fraction of BOX lying on the seat
        "center_in": poly.contains(Point((x1 + x2) / 2, (y1 + y2) / 2)),
        "bottom_in": poly.contains(Point((x1 + x2) / 2, y2 - 0.02 * h)),   # feet / lowest visible point
        "hip_in": poly.contains(Point((x1 + x2) / 2, y1 + 0.65 * h)),      # approx. hip height
        "aspect": h / (w + 1e-9),
        "box_h": h,
    }


def seat_frame_features(det: pd.DataFrame, seatmap, frames, min_conf=0.25) -> pd.DataFrame:
    """For every (frame, seat): features of the best-overlapping detection plus counts."""
    rows = []
    for f in frames:
        boxes = frame_boxes(det, f, min_conf)
        for sid, poly in seatmap.polys.items():
            feats = [box_seat_features(poly, b) | {"conf": b[4]} for b in boxes]
            feats = [x for x in feats if x["iou"] > 0]
            r = {"frame_idx": f, "seat_id": sid, "n_overlapping": len(feats)}
            if feats:
                best = max(feats, key=lambda x: x["ios"])
                r.update({k: best[k] for k in ("iou", "ios", "iob", "center_in", "bottom_in", "hip_in", "aspect", "box_h", "conf")})
                r["max_iou"] = max(x["iou"] for x in feats)
                r["any_center_in"] = any(x["center_in"] for x in feats)
                r["any_hip_in"] = any(x["hip_in"] for x in feats)
            else:
                r.update({"iou": 0.0, "ios": 0.0, "iob": 0.0, "center_in": False, "bottom_in": False,
                          "hip_in": False, "aspect": np.nan, "box_h": np.nan, "conf": 0.0, "max_iou": 0.0,
                          "any_center_in": False, "any_hip_in": False})
            rows.append(r)
    return pd.DataFrame(rows)
