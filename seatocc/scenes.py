"""Multi-scene registry and scene-level leakage-safe splitting.

The pilot scene is split by time (see notebook 01). Additional scenes are either
held out entirely (`heldout_test`) or used only for detector images
(`detector_only`). `check_no_leakage` enforces the policy and is run whenever the
scene split file is written.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import load_config, load_json, resolve, save_json
from .video import VideoAudit

ROLES = ("temporal_split", "heldout_test", "detector_only")


@dataclass
class Scene:
    key: str
    role: str
    video: str
    audit: str
    seat_map: Optional[str]
    annotations: Optional[str]
    time_lapse: object
    cfg: dict

    def video_audit(self) -> VideoAudit:
        return VideoAudit(self.cfg, audit_file=self.audit, video_path=self.video)

    def seatmap(self):
        from .geometry import SeatMap
        if not self.seat_map:
            raise ValueError(f"scene {self.key} has no seat map")
        return SeatMap.load(resolve(self.seat_map))

    def gt(self):
        from .annotation import load_annotations
        if not self.annotations:
            raise ValueError(f"scene {self.key} has no annotations")
        return load_annotations(resolve(self.annotations))

    @property
    def video_path(self):
        return resolve(self.video)

    def missing_files(self):
        need = [self.video, self.audit] + [x for x in (self.seat_map, self.annotations) if x]
        return [x for x in need if not resolve(x).exists()]


def load_scenes(cfg=None) -> dict:
    cfg = cfg or load_config()
    out = {}
    for key, d in cfg["scenes"].items():
        if d["role"] not in ROLES:
            raise ValueError(f"{key}: unknown role {d['role']!r}; expected one of {ROLES}")
        out[key] = Scene(key, d["role"], d["video"], d["audit"], d.get("seat_map"),
                         d.get("annotations"), d.get("time_lapse"), cfg)
    return out


def build_scene_splits(cfg=None) -> dict:
    """Combine the pilot's temporal split with whole-scene roles. Returns and saves a dict."""
    cfg = cfg or load_config()
    scenes = load_scenes(cfg)
    pilot_splits = load_json(cfg["splits"]["file"])
    res = {"policy": ("Scene is the unit of separation. heldout_test scenes contribute NO frame to "
                      "train/val. detector_only scenes contribute NO frame to val/test. "
                      "The temporal_split scene keeps its time-based split with gap frames."),
           "scenes": {}}
    for k, sc in scenes.items():
        entry = {"role": sc.role, "time_lapse": sc.time_lapse}
        va = sc.video_audit()
        lo, hi = va.unique_range
        if sc.role == "temporal_split":
            entry["frame_split_source"] = cfg["splits"]["file"]
            entry["gt_frames_by_split"] = pilot_splits["gt_frames_by_split"]
        elif sc.role == "heldout_test":
            gtf = sorted(int(f) for f in sc.gt().frame_idx.unique())
            entry["gt_frames_by_split"] = {"train": [], "val": [], "test": gtf}
        else:
            entry["gt_frames_by_split"] = {"train": [], "val": [], "test": []}
            entry["unlabeled_detector_frames"] = list(range(lo, hi))
            entry["note"] = "detector images only; no seat-level GT"
        entry["n_unique_frames"] = hi - lo
        res["scenes"][k] = entry
    check_no_leakage(res)
    save_json(res, cfg["scene_splits"]["file"])
    return res


def check_no_leakage(splits: dict) -> None:
    """Raise AssertionError if the scene-level policy is violated."""
    for k, e in splits["scenes"].items():
        g = e["gt_frames_by_split"]
        if e["role"] == "heldout_test":
            assert not g["train"] and not g["val"], f"{k}: held-out scene leaks into train/val"
        if e["role"] == "detector_only":
            assert not g["val"] and not g["test"], f"{k}: detector-only scene appears in val/test"
            assert not g["train"], f"{k}: detector-only scene has no seat GT; use unlabeled_detector_frames"
        sets = {s: set(g[s]) for s in ("train", "val", "test")}
        assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                    or sets["val"] & sets["test"]), f"{k}: overlapping frames between splits"
