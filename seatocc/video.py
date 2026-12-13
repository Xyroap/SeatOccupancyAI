"""Video reading, timestamp extraction and the unique-timeline mapping."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import load_config, load_json, resolve


def ffprobe_meta(path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def frame_timestamps(path) -> np.ndarray:
    """Presentation timestamp (seconds) of every decoded video frame."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return np.array([float(x.strip(",")) for x in out if x.strip(",")])   # some ffprobe builds append a trailing comma


def iter_frames(path, start=0, stop=None, step=1):
    """Yield (index, BGR frame) sequentially (reliable for VFR files)."""
    cap = cv2.VideoCapture(str(path))
    i = 0
    try:
        while True:
            ok, f = cap.read()
            if not ok or (stop is not None and i >= stop):
                break
            if i >= start and (i - start) % step == 0:
                yield i, f
            i += 1
    finally:
        cap.release()


def read_frames(path, indices) -> dict:
    """Read a set of frame indices by sequential decoding (avoids VFR seek drift)."""
    want = set(int(i) for i in indices)
    out = {}
    if not want:
        return out
    for i, f in iter_frames(path, stop=max(want) + 1):
        if i in want:
            out[i] = f
    return out


class VideoAudit:
    """Accessor for configs/video_audit.json produced by notebook 01."""

    def __init__(self, cfg=None, audit_file=None, video_path=None):
        """Default: the pilot video from cfg["video"]. Pass audit_file/video_path for another scene."""
        cfg = cfg or load_config()
        self.cfg = cfg
        self.data = load_json(audit_file or cfg["video"]["audit_file"])
        self.video_path = resolve(video_path or cfg["video"]["path"])
        self.timestamps = np.array(self.data["timestamps_s"])

    @property
    def n_frames(self):
        return self.data["n_frames"]

    @property
    def fps(self):
        return self.data["fps_effective"]

    @property
    def unique_range(self):
        return tuple(self.data["unique_range"])  # [start, stop) on decoded indices

    def canonical_index(self, i: int) -> int:
        """Map a decoded frame index to the unique-timeline frame showing the same content."""
        for seg in self.data["duplicate_segments"]:
            if seg["start"] <= i < seg["stop"]:
                return int(round(i + seg["offset"]))
        return int(i)

    def seconds_to_frames(self, s: float) -> int:
        return max(1, int(round(s * self.fps)))
