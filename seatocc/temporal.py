"""Phase 6: per-seat temporal state machines on a per-frame evidence stream.

All timers are in SECONDS of the video's own PTS clock (never frame counts), so they stay valid
for variable-frame-rate video. For time-lapse clips the PTS clock is NOT real time: seconds
reported there are "clip seconds" only.

Variants
  raw         : state = per-frame evidence (no memory). Baseline.
  hysteresis  : EMPTY->OCCUPIED needs evidence continuously for `confirm_s`;
                OCCUPIED->EMPTY needs absence continuously for `release_s`.
  hold        : hysteresis + while a person box overlaps the seat polygon but gives no hip evidence
                ("someone is covering / standing at the seat"), the release timer is PAUSED (neither
                advances nor resets): occlusion must not empty a seat.
Transitions are reported at the time the state FLIPS (when the system would announce it).
"""
from __future__ import annotations

import numpy as np


def run_state_machine(t, evidence, hold=None, confirm_s=0.5, release_s=2.0, initial=None):
    """t: (n,) seconds, strictly increasing. evidence: (n,) bool. hold: optional (n,) bool.
    Returns (state (n,) bool, flips list of (frame_index, new_state))."""
    t = np.asarray(t, float); ev = np.asarray(evidence, bool)
    hold = np.zeros(len(ev), bool) if hold is None else np.asarray(hold, bool)
    assert len(t) == len(ev) == len(hold) and (np.diff(t) > 0).all(), "t must be strictly increasing"
    state = bool(ev[0]) if initial is None else bool(initial)
    out = np.empty(len(ev), bool); flips = []; since = None
    for i in range(len(ev)):
        if not state:                                   # EMPTY: look for sustained evidence
            if ev[i]:
                since = t[i] if since is None else since
                if t[i] - since >= confirm_s:
                    state, since = True, None; flips.append((i, True))
            else:
                since = None
        else:                                           # OCCUPIED: look for sustained absence
            if ev[i]:
                since = None
            elif hold[i]:
                pass                                    # covered/occluded: freeze the timer
            else:
                since = t[i] if since is None else since
                if t[i] - since >= release_s:
                    state, since = False, None; flips.append((i, False))
        out[i] = state
    return out, flips


def count_toggles(state) -> int:
    s = np.asarray(state, bool); return int((s[1:] != s[:-1]).sum())
