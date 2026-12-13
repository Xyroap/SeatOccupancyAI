import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from seatocc.tables import seat_to_table, table_counts, count_errors
seats = {"A": {"type": "seat", "table_id": "T1"}, "B": {"type": "seat", "table_id": "T1"}, "C": {"type": "seat", "table_id": "T2"}, "X": {"type": "control"}}
s2t = seat_to_table(seats); assert s2t == {"A": "T1", "B": "T1", "C": "T2"}
st = pd.DataFrame({"frame_idx": [0, 0, 0, 0], "seat_id": ["A", "B", "C", "X"], "occupied": [True, True, False, True]})
c = table_counts(st, s2t).set_index("table_id"); assert c.occupied["T1"] == 2 and c.occupied["T2"] == 0 and c.capacity["T1"] == 2   # control ignored
tr = pd.DataFrame({"frame_idx": [0, 0], "table_id": ["T1", "T2"], "occupied": [1, 0]}); r = count_errors(table_counts(st, s2t)[["frame_idx", "table_id", "occupied"]], tr)
assert r["exact"] == 0.5 and r["mae"] == 0.5 and r["free_table_acc"] == 1.0, r
try: seat_to_table({"A": {"type": "seat"}}); raise SystemExit("not rejected")
except ValueError: pass
print("tables tests ok")
