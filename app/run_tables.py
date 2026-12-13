"""SeatOccupancyAI app v0 - people per table from a fixed-camera video.

  python app/run_tables.py --video V.mp4 --zones zones.json [--out outputs/app] [--config configs/pipeline.yaml]

zones.json: {"meta": {"frame_size": [W, H], ...}, "tables": {"T1": {"poly": [[x, y], ...]}, ...}}
Outputs (in --out): <name>_annotated.mp4, <name>_counts.csv, <name>_summary.json.
Logic lives in seatocc/ (detector, table zones, temporal smoothing); this file only wires it together.
PROTOTYPE: figures it shows are not validated until Phase 7.
"""
import argparse, json, sys, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd, yaml
from shapely.geometry import Polygon
from seatocc.config import resolve
from seatocc.detection import load_model, run_on_frames, frame_boxes
from seatocc.video import frame_timestamps, iter_frames
from seatocc.tablezone import table_zone_counts, table_zone_counts_still, smooth_counts
from seatocc.tracking import track_boxes, mark_settled

COLORS = [(0, 255, 0), (0, 165, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (128, 0, 255), (0, 128, 255)]


def load_zones(d, frame_size):
    fs = d.get("meta", {}).get("frame_size")
    if fs and list(fs) != list(frame_size):
        raise SystemExit(f"zones were drawn for frame size {fs} but the video is {list(frame_size)}; redraw or rescale the zones")
    zones = {k: Polygon(v["poly"]) for k, v in d["tables"].items()}
    for k, p in zones.items():
        if not p.is_valid or p.area < 100: raise SystemExit(f"zone {k} is invalid or tiny")
    for k, v in d["tables"].items():
        if v.get("capacity") is not None and int(v["capacity"]) < 1: raise SystemExit(f"table {k}: capacity must be at least 1")
    return zones, {k: v["poly"] for k, v in d["tables"].items()}


def camera_shift(ref_gray, gray, scale):
    (dx, dy), _ = cv2.phaseCorrelate(np.float32(ref_gray), np.float32(gray)); return float(np.hypot(dx, dy)) * scale


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--video", required=True); ap.add_argument("--zones", required=True)
    ap.add_argument("--out", default="outputs/app"); ap.add_argument("--config", default="configs/pipeline.yaml"); ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(); cfg = yaml.safe_load(open(resolve(a.config)))
    summ = process(a.video, json.load(open(a.zones)), cfg, a.out, a.max_frames)
    print(json.dumps({k: summ[k] for k in ("frames", "max_camera_shift_px", "camera_moved", "final_counts", "peak_counts")}))
    if summ["camera_moved"]: print("WARNING: the view moved; zones are probably wrong.")


def process(video, zones_data, cfg, out, max_frames=None, progress=None):
    """Run the whole pipeline. progress(fraction, text) is optional. Returns the summary dict (also written to JSON)."""
    class a:  # keeps the original variable names below
        pass
    a.video, a.zones, a.max_frames = video, zones_data, max_frames
    out = Path(out); out.mkdir(parents=True, exist_ok=True); name = Path(a.video).stem
    prog = progress or (lambda f, t: None)
    cap = cv2.VideoCapture(a.video); W, H = int(cap.get(3)), int(cap.get(4)); cap.release()
    zones, zpoly = load_zones(a.zones, (W, H)); T = frame_timestamps(a.video); N = len(T) if a.max_frames is None else min(len(T), a.max_frames)
    model = load_model(cfg["detector"]["weights"]); dc = cfg["detector"]; cc = cfg["counting"]
    # pass 1: detection + camera check
    parts, shifts, ref = [], [], None; buf = {}
    for i, f in iter_frames(a.video, stop=N):
        buf[i] = f
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY), (5, 5), 0); ref = g if ref is None else ref; shifts.append(camera_shift(ref, g, W / 320))
        if len(buf) == 30 or i == N - 1:
            prog(0.5 * (i + 1) / N, f"detecting people: frame {i + 1}/{N}")
            d, _ = run_on_frames(model, frames=buf, imgsz=dc["imgsz"], conf=0.05, iou=dc["nms_iou"], classes=[dc["person_class_id"]], device="cpu", progress=False); parts.append(d); buf = {}
    det = pd.concat(parts); frames = list(range(N))
    still = bool(cc.get("require_still", False)); trk = None
    if still:  # passers-by: only people who are (nearly) motionless for dwell_s count
        trk = mark_settled(track_boxes(det, frames, T, dc["decision_conf"], cc["hip_frac"]), T, cc["dwell_s"], cc["max_move_h"])
        raw = table_zone_counts_still(trk, zones, frames)
    else:
        raw = table_zone_counts(det, zones, frames, dc["decision_conf"], cc["hip_frac"], cc.get("max_aspect"))
    sm = pd.concat([pd.DataFrame({"frame_idx": g.frame_idx.values, "time_s": T[g.frame_idx.values], "table_id": k, "raw": g["count"].values,
                                  "count": smooth_counts(T[g.frame_idx.values], g["count"].values, cc["confirm_s"], cc["release_s"])}) for k, g in raw.sort_values("frame_idx").groupby("table_id")])
    caps = {k: int(v["capacity"]) for k, v in a.zones["tables"].items() if v.get("capacity")}
    if caps:  # seats still free = capacity - people counted (never below 0; "over" flags more people than seats)
        sm["capacity"] = sm.table_id.map(caps); sm["free_seats"] = (sm.capacity - sm["count"]).clip(lower=0); sm["over_capacity"] = sm["count"] > sm.capacity
    sm.sort_values(["frame_idx", "table_id"]).to_csv(out / f"{name}_counts.csv", index=False)
    cnt = {(r.frame_idx, r.table_id): r.count for r in sm.itertuples()}
    # pass 2: annotated video
    tmp = out / f"{name}_tmp.mp4"; vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), N / (T[N - 1] - T[0]) if N > 1 else 25, (W, H))
    for i, f in iter_frames(a.video, stop=N):
        if i % 30 == 0: prog(0.5 + 0.45 * i / N, f"drawing video: frame {i}/{N}")
        for (k, poly), c in zip(zpoly.items(), COLORS * 4):
            cv2.polylines(f, [np.array(poly, np.int32)], True, c, 2)
        if still:  # magenta = settled (can be counted), yellow = moving / just arrived (not counted)
            for r in trk[trk.frame_idx == i].itertuples():
                col = (255, 0, 255) if r.settled else (0, 255, 255); cv2.rectangle(f, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (200, 200, 200), 1); cv2.circle(f, (int(r.hip_x), int(r.hip_y)), 4, col, -1)
        else:
          for x1, y1, x2, y2, c in frame_boxes(det, i, dc["decision_conf"]):
            ma = cc.get("max_aspect"); standing = ma is not None and (y2 - y1) > ma * max(x2 - x1, 1e-6)   # yellow = standing/walking, not counted
            hip = (int((x1 + x2) / 2), int(y1 + cc["hip_frac"] * (y2 - y1))); cv2.rectangle(f, (int(x1), int(y1)), (int(x2), int(y2)), (200, 200, 200), 1); cv2.circle(f, hip, 4, (0, 255, 255) if standing else (255, 0, 255), -1)
        for row, ((k, poly), c) in enumerate(zip(zpoly.items(), COLORS * 4)):
            n = cnt[(i, k)]; cv2.putText(f, f"{k}: {n}/{caps[k]} seats - {max(caps[k] - n, 0)} free" if k in caps else f"{k}: {n} - {'OCCUPIED' if n else 'FREE'}", (12, 30 + 30 * row), 0, 0.9, c, 2)
        if len(caps) == len(zones):
            tot, occ = sum(caps.values()), sum(min(cnt[(i, k)], caps[k]) for k in zones); cv2.putText(f, f"TOTAL: {occ}/{tot} seats used - {tot - occ} free", (12, 30 + 30 * len(zones)), 0, 0.9, (255, 255, 255), 2)
        if max(shifts[: i + 1]) > cfg["camera_check"]["max_shift_px"]: cv2.putText(f, "CAMERA MOVED - REDRAW ZONES", (12, H - 20), 0, 1.0, (0, 0, 255), 3)
        cv2.putText(f, f"t={T[i]:.2f}s  PROTOTYPE (not validated)", (W - 520, H - 20), 0, 0.6, (255, 255, 255), 1); vw.write(f)
    vw.release(); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", str(out / f"{name}_annotated.mp4")], check=True); tmp.unlink()
    summ = {"video": a.video, "frames": N, "duration_pts_s": float(T[N - 1] - T[0]), "frame_size": [W, H], "pipeline_status": cfg["status"], "config": cfg, "max_camera_shift_px": float(max(shifts)),
            "camera_moved": bool(max(shifts) > cfg["camera_check"]["max_shift_px"]), "final_counts": {k: int(cnt[(N - 1, k)]) for k in zones}, "peak_counts": {k: int(sm[sm.table_id == k]["count"].max()) for k in zones}}
    if caps and len(caps) == len(zones):
        summ["capacity"] = caps; summ["total_seats"] = sum(caps.values()); summ["free_seats_last_frame"] = {k: max(caps[k] - summ["final_counts"][k], 0) for k in zones}
        summ["total_free_seats_last_frame"] = sum(summ["free_seats_last_frame"].values())
    json.dump(summ, open(out / f"{name}_summary.json", "w"), indent=1); prog(1.0, "done")
    summ["files"] = {"video": str(out / f"{name}_annotated.mp4"), "counts": str(out / f"{name}_counts.csv"), "summary": str(out / f"{name}_summary.json")}
    return summ


if __name__ == "__main__":
    main()
