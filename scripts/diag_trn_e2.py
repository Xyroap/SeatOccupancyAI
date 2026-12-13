"""Diagnostic for TRN-E2 (not a selection step): why did fine-tuning make YOLO26s worse on the held-out restaurant?
Compares s-pretrained vs s-fine-tuned detections on the 54 GT frames, and the box-size statistics of the training labels."""
import sys, glob; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from seatocc.config import load_config
from seatocc.scenes import load_scenes
from seatocc.detection import load_model, run_on_frames
from seatocc.video import read_frames
sc = load_scenes(load_config())["mixkit_restaurant_4385"]; fr = sorted(sc.gt().frame_idx.unique()); frames = read_frames(sc.video_path, fr)
D = {}
for k, w in (("s_pre", "models/pretrained/yolo26s.pt"), ("s_ft", "outputs/experiments/TRN-E2/20261203-203856/best.pt")):
    d, _ = run_on_frames(load_model(w), frames=frames, imgsz=640, conf=0.05, iou=0.5, classes=[0], device="cpu", progress=False); d["h"] = d.y2 - d.y1; D[k] = d
rows = []
for k, d in D.items():
    for c in (0.05, 0.1, 0.25, 0.5):
        x = d[d.conf >= c]; rows.append({"model": k, "conf>=": c, "boxes/frame": len(x) / len(fr), "median box h (px)": x.h.median(), "boxes h<80px /frame": (x.h < 80).sum() / len(fr)})
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("\nconfidence quantiles (all boxes >=0.05):"); print(pd.DataFrame({k: d.conf.quantile([.5, .75, .9]) for k, d in D.items()}).round(3))
# training-label box sizes (YOLO txt: cls xc yc w h, normalised) vs restaurant 720p height
hs = []
for f in glob.glob("dataset/yolo_pseudo/train/labels/*.txt"):
    for l in open(f): hs.append(float(l.split()[4]))
hs = np.array(hs); print(f"\ntrain labels: {len(hs)} boxes in {len(glob.glob('dataset/yolo_pseudo/train/labels/*.txt'))} images, per image {len(hs)/201:.1f}; normalised height quantiles 10/50/90%:", np.percentile(hs, [10, 50, 90]).round(3), "| share <0.12:", round((hs < .12).mean(), 3))
H = 720; x = D["s_pre"][D["s_pre"].conf >= .25].h / H; print("restaurant s_pre boxes normalised height quantiles 10/50/90%:", np.percentile(x, [10, 50, 90]).round(3), "| share <0.12:", round((x < .12).mean(), 3))

# sensitivity only (restaurant is the test scene: nothing is selected from this)
from seatocc.features import seat_frame_features
from seatocc.metrics import binary_metrics
gt, sm = sc.gt(), sc.seatmap(); out = []
for k, d in D.items():
    for c in (0.10, 0.25, 0.50):
        ev = gt.merge(seat_frame_features(d, sm, fr, min_conf=c), on=["frame_idx", "seat_id"]); ev = ev[ev.underlying_occupancy != "NA"]
        m = binary_metrics((ev.underlying_occupancy == "OCCUPIED").values, ev.any_hip_in); out.append({"model": k, "conf": c, "f1": m["f1"], "recall": m["recall"], "fpr": m["fpr"]})
print("\nR4 sensitivity to the decision threshold (diagnostic only):"); print(pd.DataFrame(out).round(3).to_string(index=False))
