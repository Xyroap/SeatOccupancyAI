import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from shapely.geometry import Polygon
from seatocc.tablezone import table_zone_counts, smooth_counts
Z = {"T1": Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]), "T2": Polygon([(200, 0), (300, 0), (300, 100), (200, 100)])}
# hip = y1 + .65*h : boxes of height 100 starting at y=-30 -> hip y=35 (inside); x centre decides the table
det = pd.DataFrame([dict(frame_idx=0, x1=20, y1=-30, x2=60, y2=70, conf=.9), dict(frame_idx=0, x1=50, y1=-30, x2=90, y2=70, conf=.9),
                    dict(frame_idx=0, x1=230, y1=-30, x2=270, y2=70, conf=.9), dict(frame_idx=0, x1=500, y1=-30, x2=540, y2=70, conf=.9),
                    dict(frame_idx=0, x1=20, y1=-30, x2=60, y2=70, conf=.1)])       # last: below conf threshold
c = table_zone_counts(det, Z, [0]).set_index("table_id")["count"]; assert c["T1"] == 2 and c["T2"] == 1, c
assert (table_zone_counts(det.iloc[0:0], Z, [0])["count"] == 0).all()
t = np.arange(0, 20, 0.1)
raw = np.full(len(t), 2); raw[50:56] = 0; raw[100:104] = 3           # 0.6 s dropout and a 0.4 s spike
s = smooth_counts(t, raw, 0.5, 2.0); assert (s == 2).all(), "short dropout/spike must not change the count"
raw = np.full(len(t), 1); raw[80:] = 3; s = smooth_counts(t, raw, 0.5, 2.0); assert s[79] == 1 and s[-1] == 3 and 8.4 <= t[np.argmax(s == 3)] <= 8.7
raw = np.full(len(t), 3); raw[80:] = 1; s = smooth_counts(t, raw, 0.5, 2.0); assert s[90] == 3 and s[-1] == 1 and 9.9 <= t[np.argmax(s == 1)] <= 10.3
tv = np.cumsum(np.random.default_rng(0).uniform(.02, .2, 300)); rv = (tv > 5).astype(int)
s = smooth_counts(tv, rv, 0.5, 2.0); assert s[0] == 0 and s[-1] == 1                    # irregular timestamps
try: smooth_counts([0, 1, 1], [1, 1, 1]); raise SystemExit("not rejected")
except AssertionError: pass
# posture cue: a tall box (h/w = 3) inside the zone is a standing person and is skipped; a seated-like box (h/w = 1.5) still counts
d2 = pd.DataFrame([dict(frame_idx=0, x1=20, y1=-30, x2=50, y2=70, conf=.9), dict(frame_idx=0, x1=50, y1=-30, x2=90, y2=30, conf=.9)])   # h/w = 3.3 and 1.5
assert table_zone_counts(d2, Z, [0])["count"].iloc[0] == 2 and table_zone_counts(d2, Z, [0], max_aspect=2.4)["count"].iloc[0] == 1
print("tablezone tests ok")
