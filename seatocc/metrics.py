"""Evaluation metrics: binary occupancy metrics and box-level detection matching."""
from __future__ import annotations

import numpy as np
import pandas as pd


def binary_metrics(y_true, y_pred) -> dict:
    """y_* are boolean arrays (True = OCCUPIED / positive)."""
    t, p = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp, tn = int((t & p).sum()), int((~t & ~p).sum())
    fp, fn = int((~t & p).sum()), int((t & ~p).sum())
    n = tp + tn + fp + fn
    div = lambda a, b: a / b if b else float("nan")
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": div(tp + tn, n), "precision": prec, "recall": rec,
            "f1": div(2 * prec * rec, prec + rec) if tp else 0.0,
            "specificity": div(tn, tn + fp), "fpr": div(fp, fp + tn), "fnr": div(fn, fn + tp)}


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def match_frame(pred: np.ndarray, gt: np.ndarray, thr=0.5):
    """Greedy (confidence-ordered) matching. pred rows: x1,y1,x2,y2,conf. Returns (tp flags, conf, matched gt idx)."""
    order = np.argsort(-pred[:, 4]) if len(pred) else np.array([], int)
    ious = box_iou(pred[order, :4], gt[:, :4]) if len(pred) and len(gt) else np.zeros((len(order), len(gt)))
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(order), bool); midx = -np.ones(len(order), int)
    for k in range(len(order)):
        if len(gt) == 0:
            break
        cand = np.where(~used, ious[k], -1)
        j = int(np.argmax(cand))
        if cand[j] >= thr:
            used[j] = True; tp[k] = True; midx[k] = j
    return tp, pred[order, 4] if len(pred) else np.array([]), used


def average_precision(tp_all, conf_all, n_gt):
    if n_gt == 0:
        return float("nan")
    o = np.argsort(-conf_all)
    tp = np.asarray(tp_all)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def detection_eval(pred_by_frame: dict, gt_by_frame: dict, iou_thrs=(0.5,), conf_thr=0.25):
    """AP over frames for each IoU threshold + P/R at conf_thr (IoU 0.5).

    pred_by_frame/gt_by_frame: {frame: ndarray (x1,y1,x2,y2,conf)}."""
    out = {}
    frames = sorted(gt_by_frame)
    n_gt = sum(len(gt_by_frame[f]) for f in frames)
    for thr in iou_thrs:
        tps, confs = [], []
        for f in frames:
            p = pred_by_frame.get(f, np.zeros((0, 5)))
            tp, c, _ = match_frame(p, gt_by_frame[f], thr)
            tps.append(tp); confs.append(c)
        out[f"AP@{thr:.2f}"] = average_precision(np.concatenate(tps), np.concatenate(confs), n_gt)
    tp_n = fp_n = 0; missed = []
    for f in frames:
        p = pred_by_frame.get(f, np.zeros((0, 5)))
        p = p[p[:, 4] >= conf_thr] if len(p) else p
        tp, _, used = match_frame(p, gt_by_frame[f], 0.5)
        tp_n += int(tp.sum()); fp_n += int((~tp).sum())
        missed += [(f, *gt_by_frame[f][j, :4]) for j in np.where(~used)[0]]
    out.update({"n_gt": n_gt, "tp": tp_n, "fp": fp_n, "fn": n_gt - tp_n,
                "precision": tp_n / max(tp_n + fp_n, 1), "recall": tp_n / max(n_gt, 1)})
    if len(iou_thrs) > 1:
        out["AP@[.50:.95]"] = float(np.nanmean([out[f"AP@{t:.2f}"] for t in iou_thrs]))
    return out, pd.DataFrame(missed, columns=["frame_idx", "x1", "y1", "x2", "y2"])
