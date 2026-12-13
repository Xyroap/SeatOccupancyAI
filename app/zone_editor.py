"""Pure helpers for drawing table zones by clicking on a frame (no Streamlit import, so they are unit-tested)."""
from __future__ import annotations
from shapely.geometry import Polygon

MIN_AREA_PX = 100


def scale_click(x, y, shown_w, shown_h, frame_w, frame_h):
    """Click in the displayed image -> pixel in the ORIGINAL frame (rounded, clamped)."""
    X = int(round(x * frame_w / shown_w)); Y = int(round(y * frame_h / shown_h))
    return min(max(X, 0), frame_w - 1), min(max(Y, 0), frame_h - 1)


def close_polygon(points, frame_size):
    """Return (ok, message). A zone needs >=3 points, a valid (non self-intersecting) polygon and a non-tiny area."""
    if len(points) < 3: return False, "need at least 3 points"
    p = Polygon(points)
    if not p.is_valid: return False, "the outline crosses itself; undo a point or start again"
    if p.area < MIN_AREA_PX: return False, "the zone is too small"
    W, H = frame_size
    if any(not (0 <= x < W and 0 <= y < H) for x, y in points): return False, "a point is outside the frame"
    return True, "ok"


def overlap_warnings(tables: dict, min_frac=0.05):
    """tables: {name: [[x, y], ...]}. Warn when two zones overlap by more than min_frac of the smaller one (a person could be counted twice)."""
    out = []; names = list(tables); polys = {k: Polygon(v) for k, v in tables.items()}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = polys[a].intersection(polys[b]).area; small = min(polys[a].area, polys[b].area)
            if small > 0 and inter / small > min_frac: out.append(f"{a} and {b} overlap by {100 * inter / small:.0f}% of the smaller zone")
    return out


def to_json(tables: dict, frame_size, video="", status="DRAFT - drawn in the app; needs human validation", capacities: dict | None = None):
    """capacities: {table: number of seats} (optional). Needed to report free seats."""
    caps = capacities or {}
    return {"meta": {"video": video, "frame_size": list(frame_size), "status": status},
            "tables": {k: {"poly": [list(map(int, p)) for p in v], **({"capacity": int(caps[k])} if caps.get(k) else {})} for k, v in tables.items()}}


def capacities_from_json(d: dict):
    return {k: int(v["capacity"]) for k, v in d["tables"].items() if v.get("capacity")}


def from_json(d: dict):
    return {k: [list(map(int, p)) for p in v["poly"]] for k, v in d["tables"].items()}
