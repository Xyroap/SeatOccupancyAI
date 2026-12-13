"""Seat map (polygon) loading, saving, validation and drawing."""
from __future__ import annotations

import datetime as _dt

import cv2
import numpy as np
from shapely.geometry import Polygon, box as shp_box

from .config import load_json, save_json

STATE_COLORS = {  # BGR
    "EMPTY": (80, 200, 80),
    "OCCUPIED": (40, 40, 230),
    "OCCLUDED": (0, 200, 255),
    "UNKNOWN": (170, 170, 170),
}


class SeatMap:
    def __init__(self, seats: dict, meta: dict | None = None):
        self.seats = seats
        self.meta = meta or {}
        self.polys = {k: Polygon(v["poly"]) for k, v in seats.items()}

    # ---- io -------------------------------------------------------------
    @classmethod
    def load(cls, rel):
        d = load_json(rel)
        return cls(d["seats"], d.get("meta", {}))

    def save(self, rel, **meta):
        m = dict(self.meta)
        m.update(meta)
        m["saved_at"] = _dt.datetime.now().isoformat(timespec="seconds")
        return save_json({"meta": m, "seats": self.seats}, rel)

    # ---- queries ----------------------------------------------------------
    @property
    def ids(self):
        return list(self.seats)

    def seat_ids(self, include_controls=True):
        return [k for k, v in self.seats.items() if include_controls or v.get("type") == "seat"]

    def validate(self, width, height) -> list[str]:
        """Return a list of problems (empty list == valid)."""
        problems = []
        for k, p in self.polys.items():
            if not p.is_valid:
                problems.append(f"{k}: self-intersecting polygon")
            if p.area < 500:
                problems.append(f"{k}: tiny polygon ({p.area:.0f} px²)")
            x0, y0, x1, y1 = p.bounds
            if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
                problems.append(f"{k}: outside frame")
        return problems

    def overlap_matrix(self):
        """Fraction of seat i's area covered by seat j (image-space overlap)."""
        ids = self.ids
        m = np.zeros((len(ids), len(ids)))
        for a, i in enumerate(ids):
            for b, j in enumerate(ids):
                if a != b:
                    m[a, b] = self.polys[i].intersection(self.polys[j]).area / self.polys[i].area
        return ids, m

    # ---- drawing ------------------------------------------------------------
    def draw(self, img, states: dict | None = None, thickness=3, label=True, font_scale=0.8):
        out = img.copy()
        for k, v in self.seats.items():
            pts = np.array(v["poly"], np.int32)
            if states and k in states:
                c = STATE_COLORS.get(states[k], (255, 255, 255))
            else:
                c = (0, 200, 255) if v.get("type") == "control" else (0, 255, 0)
            cv2.polylines(out, [pts], True, c, thickness)
            if label:
                x, y = pts.min(0)
                txt = k if not (states and k in states) else f"{k}:{states[k]}"
                (tw, th), _ = cv2.getTextSize(txt, 0, font_scale, 2)
                cv2.rectangle(out, (int(x), int(y)), (int(x) + tw + 6, int(y) + th + 8), (0, 0, 0), -1)
                cv2.putText(out, txt, (int(x) + 3, int(y) + th + 3), 0, font_scale, c, 2)
        return out

    def crop(self, img, seat_id, pad=40):
        x0, y0, x1, y1 = (int(v) for v in self.polys[seat_id].bounds)
        h, w = img.shape[:2]
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
        sub = img[y0:y1, x0:x1].copy()
        pts = np.array(self.seats[seat_id]["poly"], np.int32) - np.array([x0, y0])
        cv2.polylines(sub, [pts], True, (0, 255, 0), 2)
        return sub


def bbox_polygon(b):
    x0, y0, x1, y1 = b
    return shp_box(x0, y0, x1, y1)
