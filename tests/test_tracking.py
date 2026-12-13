import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from shapely.geometry import Polygon
from seatocc.tracking import track_boxes, mark_settled
from seatocc.tablezone import table_zone_counts_still
fps = 10; N = 60; times = np.arange(N) / fps                      # 6 s
Z = {"T": Polygon([(0, 0), (400, 0), (400, 300), (0, 300)])}
rows = []
for f in range(N):
    rows.append(dict(frame_idx=f, x1=100 + (f % 2), y1=50, x2=140 + (f % 2), y2=150, conf=.9))        # seated: jitters 1 px
    x = 20 + f * 8                                                                                      # walker: 80 px/s, box height 100 (0.8 h/s)
    rows.append(dict(frame_idx=f, x1=x, y1=50, x2=x + 40, y2=150, conf=.9))
det = pd.DataFrame(rows)
tr = mark_settled(track_boxes(det, range(N), times), times, 1.0, 0.25)
assert tr.track_id.nunique() == 2, tr.track_id.nunique()                                                # no id switches/splits
seated = tr.groupby('track_id').x1.max().loc[lambda v: v <= 101].index.values; assert len(seated) == 1
s = tr[tr.track_id == seated[0]]; assert not s[times[s.frame_idx.values] < 1.0].settled.any() and s[times[s.frame_idx.values] >= 1.0].settled.all()
w = tr[tr.track_id != seated[0]]; assert not w.settled.any(), "a walker must never be settled"
c = table_zone_counts_still(tr, Z, range(N)).set_index("frame_idx")
assert c.loc[5, "count"] == 0 and c.loc[5, "passing"] == 2 and c.loc[40, "count"] == 1 and c.loc[40, "passing"] == 1
# a track that vanishes for >max_gap gets a new id; empty input works
d2 = det[~det.frame_idx.between(20, 40)]; assert track_boxes(d2, range(N), times, max_gap_s=1.0).track_id.nunique() >= 3
e = track_boxes(det.iloc[0:0], range(N), times); assert len(mark_settled(e, times)) == 0 and (table_zone_counts_still(e, Z, range(3))["count"] == 0).all()
print("tracking tests ok")
