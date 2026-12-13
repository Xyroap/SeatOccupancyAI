"""Teacher pseudo-labels (YOLO26x @1280) -> YOLO-format person dataset for TRN-E1.

Sources (leakage policy from configs/scene_splits.json):
  pilot  : unique-timeline TRAIN range -> train, VAL range -> val (every STEP_PILOT-th frame)
  office : detector_only scene -> train (every STEP_OFFICE-th frame)
  restaurant (heldout_test): NEVER exported.
Teacher boxes with conf >= TEACHER_CONF are written as class 0. These are pseudo-labels, not human labels.
"""
import sys, json, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from seatocc.config import load_config, load_json, resolve
from seatocc.scenes import load_scenes, check_no_leakage
from seatocc.detection import load_model, predict_frame, sha256
from seatocc.video import iter_frames

STEP_PILOT, STEP_OFFICE, TEACHER_CONF = 3, 5, 0.5
cfg = load_config(); sc = load_scenes(cfg); check_no_leakage(load_json(cfg["scene_splits"]["file"]))
sp = load_json(cfg["splits"]["file"])
out = resolve("dataset/yolo_pseudo")
jobs = []  # (scene, split, frame_set)
r = sp["ranges"]
jobs.append(("pilot_test_image_3", "train", set(range(*r["train"]))))
jobs.append(("pilot_test_image_3", "val", set(range(*r["val"]))))
ou = sc["mixkit_office_914"].video_audit().unique_range
jobs.append(("mixkit_office_914", "train", set(range(*ou))))
teacher = load_model("models/pretrained/yolo26x.pt", threads=2)
manifest = []
for scene, split, fs in jobs:
    assert sc[scene].role != "heldout_test"
    step = STEP_OFFICE if scene == "mixkit_office_914" else STEP_PILOT
    want = sorted(f for f in fs if f % step == 0)
    (out / split / "images").mkdir(parents=True, exist_ok=True); (out / split / "labels").mkdir(parents=True, exist_ok=True)
    wset = set(want); stop = max(want) + 1
    for i, f in iter_frames(sc[scene].video_path, stop=stop):
        if i not in wset: continue
        d, _ = predict_frame(teacher, f, imgsz=1280, conf=0.05, iou=0.5)
        keep = [b for b in d if b[4] >= TEACHER_CONF]
        H, W = f.shape[:2]; name = f"{scene}_f{i:04d}"
        cv2.imwrite(str(out / split / "images" / f"{name}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(out / split / "labels" / f"{name}.txt", "w") as fh:
            for x1, y1, x2, y2, c, _ in keep:
                fh.write(f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}\n")
        manifest.append((scene, split, i, len(keep)))
        print(scene, split, i, len(keep), flush=True)
with open(out / "manifest.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["scene", "split", "frame", "n_teacher_boxes"]); w.writerows(manifest)
(out / "data.yaml").write_text(f"path: {out}\ntrain: train/images\nval: val/images\nnames:\n  0: person\n")
json.dump({"teacher": "yolo26x.pt", "teacher_sha256_16": sha256("models/pretrained/yolo26x.pt"), "imgsz": 1280,
           "teacher_conf": TEACHER_CONF, "step_pilot": STEP_PILOT, "step_office": STEP_OFFICE,
           "label_status": "PSEUDO-LABELS from teacher, not human-verified"}, open(out / "provenance.json", "w"), indent=1)
print("DONE", len(manifest))
