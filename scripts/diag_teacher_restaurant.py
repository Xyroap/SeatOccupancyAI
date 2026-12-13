"""Ad-hoc diagnostic (was run inline once; this file is the same code, not re-executed):
teacher YOLO26x@1280 on the held-out restaurant GT frames -> upper bound for distillation, and how many
R4 misses still have an overlapping box (rule/geometry problem vs detection problem)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seatocc.scenes import load_scenes
from seatocc.detection import load_model, run_on_frames
from seatocc.features import seat_frame_features
from seatocc.metrics import binary_metrics
from seatocc.video import read_frames
sc = load_scenes()["mixkit_restaurant_4385"]; sm, gt = sc.seatmap(), sc.gt(); fr = sorted(gt.frame_idx.unique())
det, _ = run_on_frames(load_model("models/pretrained/yolo26x.pt"), frames=read_frames(sc.video_path, fr), imgsz=1280, conf=0.05, iou=0.5, classes=[0], device="cpu", progress=False)
for conf in (0.25, 0.5):
    ev = gt.merge(seat_frame_features(det, sm, fr, min_conf=conf), on=["frame_idx", "seat_id"]); ev = ev[ev.underlying_occupancy != "NA"]
    y = ev.underlying_occupancy == "OCCUPIED"; print(conf, binary_metrics(y, ev.any_hip_in)); fn = ev[y & ~ev.any_hip_in]; print("FN with overlapping box:", (fn.n_overlapping > 0).sum(), "of", len(fn))
