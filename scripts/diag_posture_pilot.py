"""OCC-E8c: posture cue (box height/width) to separate seated from standing/walking people. Pilot clip, development range only.
Threshold is chosen on the TRAIN GT frames (<=359) and checked on the VAL frames (389-434); the sealed test range is not used."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from shapely.geometry import Point
from seatocc.config import load_config
from seatocc.scenes import load_scenes
from seatocc.detection import load_model, run_on_frames
from seatocc.video import read_frames
sc = load_scenes(load_config())["pilot_test_image_3"]; sm = sc.seatmap(); gt = sc.gt(); gt = gt[(gt.frame_idx <= 434) & (gt.underlying_occupancy != "NA")].copy()
fr = sorted(gt.frame_idx.unique()); det, _ = run_on_frames(load_model("models/pretrained/yolo26n.pt"), frames=read_frames(sc.video_path, fr), imgsz=640, conf=0.05, iou=0.5, classes=[0], device="cpu", progress=False)
det = det[det.conf >= 0.25].copy(); det["h"] = det.y2 - det.y1; det["asp"] = det.h / (det.x2 - det.x1); det["hx"] = (det.x1 + det.x2) / 2; det["hy"] = det.y1 + 0.65 * det.h
rows = []
for r in gt.itertuples():
    for q in det[det.frame_idx == r.frame_idx].itertuples():
        if sm.polys[r.seat_id].contains(Point(q.hx, q.hy)):
            rows.append({"frame_idx": r.frame_idx, "region": "ctrl" if r.seat_id.startswith("CTRL") else "seat", "seat_id": r.seat_id, "occupied": r.underlying_occupancy == "OCCUPIED", "asp": q.asp, "h": q.h})
P = pd.DataFrame(rows); P["grp"] = np.where(P.region == "ctrl", "control (not occupied)", np.where(P.occupied, "seat occupied (GT)", "seat empty (GT)"))
print(P.groupby("grp").asp.describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_string()); print("\nby control:"); print(P[P.region == "ctrl"].groupby("seat_id").asp.describe().round(2).to_string())
tr = P[P.frame_idx <= 359]; va = P[P.frame_idx > 359]
def rule(df, thr):  # a person counts only if aspect <= thr (not a tall standing body)
    d = df[df.asp <= thr]; return d
print("\nthreshold  | TRAIN: kept seated-occupied / kept control rows | VAL: same")
for thr in (1.8, 2.0, 2.2, 2.4, 2.6, 3.0, 99):
    f = lambda D: (f"{(D[(D.grp == 'seat occupied (GT)')].asp <= thr).mean():.2f}" if (D.grp == 'seat occupied (GT)').any() else "-", f"{(D[D.region == 'ctrl'].asp <= thr).mean():.2f}" if (D.region == 'ctrl').any() else "-")
    print(f"{thr:>8} | {f(tr)} | {f(va)}   (n_occ train {int((tr.grp == 'seat occupied (GT)').sum())}, ctrl {int((tr.region == 'ctrl').sum())}; val {int((va.grp == 'seat occupied (GT)').sum())}, {int((va.region == 'ctrl').sum())})")
