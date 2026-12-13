"""Person detection wrapper (Ultralytics YOLO) with raw-output logging."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

DET_COLUMNS = ["frame_idx", "x1", "y1", "x2", "y2", "conf", "cls"]


def sha256(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def load_model(weights, threads=None):
    import torch
    from ultralytics import YOLO

    if threads:
        torch.set_num_threads(threads)
    return YOLO(str(weights))


def predict_frame(model, frame, imgsz=640, conf=0.05, iou=0.5, nms=None, classes=(0,), device="cpu"):
    kw = dict(imgsz=imgsz, conf=conf, iou=iou, classes=list(classes), device=device, verbose=False)
    if nms is not None:
        kw["nms"] = nms
    r = model.predict(frame, **kw)[0]
    b = r.boxes
    if len(b) == 0:
        return np.zeros((0, 6), np.float32), r.speed
    return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                           b.cls.cpu().numpy()[:, None]], 1), r.speed


def run_on_frames(model, frames: dict | None = None, video=None, indices=None, progress=True, **kw):
    """Run the detector on {idx: frame} or on a video (optionally a subset of indices).

    Returns (detections DataFrame, per-frame timing DataFrame)."""
    from tqdm.auto import tqdm

    from .video import iter_frames

    if frames is not None:
        it, total = frames.items(), len(frames)
    else:
        want = None if indices is None else set(int(i) for i in indices)
        stop = None if want is None else max(want) + 1
        it = ((i, f) for i, f in iter_frames(video, stop=stop) if want is None or i in want)
        total = len(want) if want is not None else None
    rows, timing = [], []
    for i, f in tqdm(it, total=total, disable=not progress, desc="detect"):
        t0 = time.perf_counter()
        d, speed = predict_frame(model, f, **kw)
        timing.append({"frame_idx": i, "wall_ms": (time.perf_counter() - t0) * 1e3, **{f"{k}_ms": v for k, v in speed.items()}})
        for r in d:
            rows.append((i, *r.tolist()))
    det = pd.DataFrame(rows, columns=DET_COLUMNS)
    det["cls"] = det["cls"].astype(int)
    return det, pd.DataFrame(timing)


def frame_boxes(det: pd.DataFrame, frame_idx: int, min_conf=0.0) -> np.ndarray:
    d = det[(det.frame_idx == frame_idx) & (det.conf >= min_conf)]
    return d[["x1", "y1", "x2", "y2", "conf"]].to_numpy()


def draw_boxes(img, boxes, color=(255, 128, 0), thickness=2, show_conf=True):
    import cv2

    out = img.copy()
    for x1, y1, x2, y2, c in boxes[:, :5]:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        if show_conf:
            cv2.putText(out, f"{c:.2f}", (int(x1), max(12, int(y1) - 4)), 0, 0.6, color, 2)
    return out
