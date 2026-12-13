"""TRN-E1: fine-tune YOLO26n on teacher pseudo-labels (pilot-train + office). CPU, frozen backbone."""
import sys, json, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultralytics import YOLO
from seatocc.config import resolve, set_seed
from seatocc.experiments import new_run
from seatocc.detection import sha256

EXP = {"exp_id": "TRN-E1", "base_weights": "models/pretrained/yolo26n.pt", "base_sha256_16": sha256("models/pretrained/yolo26n.pt"),
       "data": "dataset/yolo_pseudo/data.yaml", "imgsz": 640, "epochs": 12, "batch": 8, "freeze": 10, "seed": 42,
       "device": "cpu", "workers": 0, "labels": "teacher pseudo-labels (yolo26x@1280, conf>=0.5), not human-verified",
       "train_sources": "pilot unique-train range + office; val: pilot val range; restaurant never used"}
set_seed(EXP["seed"])
run = new_run("TRN-E1", EXP, "finetune-pseudolabel")
m = YOLO(str(resolve(EXP["base_weights"])))
m.train(data=str(resolve(EXP["data"])), imgsz=EXP["imgsz"], epochs=EXP["epochs"], batch=EXP["batch"], freeze=EXP["freeze"],
        seed=EXP["seed"], device="cpu", workers=0, project=str(run.path), name="train", exist_ok=True, plots=True, verbose=True, amp=False)
best = run.path / "train" / "weights" / "best.pt"
shutil.copy(best, run.path / "best.pt")
print("BEST", run.path / "best.pt", sha256(run.path / "best.pt"))
