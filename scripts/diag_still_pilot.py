"""OCC-E8b: passers-by filter on the REAL-TIME pilot clip, development range only (GT frames <= 434 = train+val ranges of configs/splits.json).
The sealed test range (frames >= 464) is not touched. Controls CTRL_AISLE / CTRL_STAND are labelled EMPTY: any person counted there is a passer-by / standing false positive."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from shapely.geometry import Point
from seatocc.config import load_config
from seatocc.scenes import load_scenes
from seatocc.detection import load_model, run_on_frames
from seatocc.video import read_frames, frame_timestamps
from seatocc.tracking import track_boxes, mark_settled
sc = load_scenes(load_config())["pilot_test_image_3"]; sm = sc.seatmap(); gt = sc.gt(); gt = gt[(gt.frame_idx <= 434) & (gt.underlying_occupancy != "NA")].copy()
T = frame_timestamps(str(sc.video_path)); N = len(T); fr = list(range(N)); print("frames", N, "PTS span", round(T[-1] - T[0], 2), "s | dev GT rows", len(gt), "frames", gt.frame_idx.nunique())
det, _ = run_on_frames(load_model("models/pretrained/yolo26n.pt"), frames=read_frames(sc.video_path, fr), imgsz=640, conf=0.05, iou=0.5, classes=[0], device="cpu", progress=False)
tr0 = track_boxes(det, fr, T, 0.25, 0.65); L = tr0.groupby("track_id").size(); print("tracks", len(L), "median len", L.median(), ">=1s:", int((tr0.groupby("track_id").frame_idx.agg(lambda x: T[x.max()] - T[x.min()]) >= 1).sum()))
gt["y"] = gt.underlying_occupancy == "OCCUPIED"; gt["ctrl"] = gt.seat_id.str.startswith("CTRL")
def hit(tr, flag):
    out = []
    for r in gt.itertuples():
        g = tr[tr.frame_idx == r.frame_idx]; poly = sm.polys[r.seat_id]
        out.append(any(poly.contains(Point(a, b)) and (not flag or s) for a, b, s in zip(g.hip_x, g.hip_y, g.settled)))
    return np.array(out)
rows = []
def report(tag, h):
    seat = ~gt.ctrl.values; y = gt.y.values
    tp = (h & y & seat).sum(); fn = (~h & y & seat).sum(); fp = (h & ~y & seat).sum(); tn = (~h & ~y & seat).sum()
    rows.append({"variant": tag, "seat recall": tp / max(tp + fn, 1), "seat FPR": fp / max(fp + tn, 1), "seat F1": 2 * tp / max(2 * tp + fp + fn, 1),
                 "AISLE fp rate": h[(gt.seat_id == "CTRL_AISLE").values].mean(), "STAND fp rate": h[(gt.seat_id == "CTRL_STAND").values].mean()})
tr = mark_settled(tr0, T, 1.0, 0.25); tr["settled"] = tr["settled"].fillna(False)
report("no filter (current)", hit(tr, False))
for dw, mv in ((1.0, 0.25), (1.0, 0.5), (2.0, 0.25), (2.0, 0.5), (3.0, 0.5)):
    t2 = mark_settled(tr0, T, dw, mv); report(f"settled dwell {dw}s move<={mv}h", hit(t2, True))
print(pd.DataFrame(rows).round(3).to_string(index=False))
# separability: 1-s hip extent (box-heights) of persons sitting in GT-occupied seats vs persons inside the controls
ext = {}
for k, g in tr0.groupby("track_id"):
    t = T[g.frame_idx.values]
    for i in range(len(g)):
        if t[i] - t[0] < 1: continue
        w = (t >= t[i] - 1) & (t <= t[i]); ext[(k, g.frame_idx.values[i])] = np.hypot(np.ptp(g.hip_x.values[w]), np.ptp(g.hip_y.values[w])) / np.median(g.h.values[w])
S, C = [], []
for r in gt.itertuples():
    g = tr0[tr0.frame_idx == r.frame_idx]
    for q in g.itertuples():
        if sm.polys[r.seat_id].contains(Point(q.hip_x, q.hip_y)) and (q.track_id, q.frame_idx) in ext: (C if r.ctrl else S if r.y else []).append(ext[(q.track_id, q.frame_idx)])
q = [10, 25, 50, 75, 90]
print("\n1-s hip extent (box-heights) quantiles 10/25/50/75/90")
print("  persons in GT-occupied seats  n=%d:" % len(S), np.percentile(S, q).round(2) if S else None)
print("  persons inside the controls   n=%d:" % len(C), np.percentile(C, q).round(2) if C else None)
