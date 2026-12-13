import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app")); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zone_editor import scale_click, close_polygon, overlap_warnings, to_json, from_json
assert scale_click(480, 270, 960, 540, 1280, 720) == (640, 360) and scale_click(-5, 9999, 960, 540, 1280, 720) == (0, 719)
assert not close_polygon([(0, 0), (10, 0)], (100, 100))[0]
assert not close_polygon([(0, 0), (50, 50), (50, 0), (0, 50)], (100, 100))[0]            # bow-tie
assert not close_polygon([(0, 0), (5, 0), (5, 5)], (100, 100))[0]                         # tiny
assert not close_polygon([(0, 0), (150, 0), (50, 50)], (100, 100))[0]                     # outside frame
assert close_polygon([(0, 0), (50, 0), (50, 50), (0, 50)], (100, 100)) == (True, "ok")
T = {"A": [[0, 0], [50, 0], [50, 50], [0, 50]], "B": [[40, 0], [90, 0], [90, 50], [40, 50]], "C": [[200, 0], [250, 0], [250, 50], [200, 50]]}
w = overlap_warnings(T); assert len(w) == 1 and "A and B" in w[0], w
assert from_json(to_json(T, (300, 100))) == T and to_json(T, (300, 100))["meta"]["frame_size"] == [300, 100]
from zone_editor import capacities_from_json
j = to_json(T, (300, 100), capacities={"A": 2, "B": 0}); assert capacities_from_json(j) == {"A": 2} and "capacity" not in j["tables"]["B"] and from_json(j) == T
print("zone_editor tests ok")
