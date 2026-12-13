"""OCC-E8c check on the held-out restaurant: posture cue (max_aspect) off vs 2.4, same pipeline otherwise, restaurant clip, table counts vs draft seat-derived truth.
Parameters were declared in configs/pipeline.yaml before this run (dwell_s 1.0, max_move_h 0.25, from walking speed); nothing is tuned here."""
import sys, copy, json, tempfile; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "app"))
import pandas as pd, yaml
from seatocc.config import load_config
from seatocc.scenes import load_scenes
from seatocc.tables import seat_to_table, table_counts, count_errors
from run_tables import process
cfg = yaml.safe_load(open(ROOT / "configs/pipeline.yaml")); rest = load_scenes(load_config())["mixkit_restaurant_4385"]
zones = json.load(open(ROOT / "dataset/seat_maps/table_zones_mixkit_restaurant_4385_v1.json"))
sm = rest.seatmap(); s2t = seat_to_table(sm.seats); gt = rest.gt(); na = gt[gt.underlying_occupancy == "NA"]; bad = set(zip(na.frame_idx, na.seat_id.map(s2t)))
g2 = gt[gt.underlying_occupancy != "NA"].copy(); g2["occupied"] = g2.underlying_occupancy == "OCCUPIED"
TR = table_counts(g2[["frame_idx", "seat_id", "occupied"]], s2t)[["frame_idx", "table_id", "occupied"]]
TR = TR[[(f, t) not in bad for f, t in zip(TR.frame_idx, TR.table_id)]]; TR = TR[TR.table_id != "T1"]
res = {}
for tag, still in (("aspect OFF", None), ("aspect 2.4", 2.4)):
    c = copy.deepcopy(cfg); c["counting"]["require_still"] = False; c["counting"]["max_aspect"] = still
    s = process(str(rest.video_path), zones, c, tempfile.mkdtemp(prefix="e8_"))
    df = pd.read_csv(s["files"]["counts"]); res[tag] = df
    for col, name in (("raw", "raw"), ("count", "smoothed")):
        d = df[["frame_idx", "table_id", col]].rename(columns={col: "occupied"}); d = d[d.table_id.isin(TR.table_id.unique())]
        print(f"{tag:10s} {name:9s}", {k: round(v, 3) if isinstance(v, float) else v for k, v in count_errors(d, TR).items()})
a, b = res["aspect OFF"], res["aspect 2.4"]
print("\nframes x tables where the smoothed count is lower with the filter:", int((b["count"].values < a["count"].values).sum()), "of", len(a), "| higher:", int((b["count"].values > a["count"].values).sum()))
print("mean raw count per table-frame OFF/ON:", round(a.raw.mean(), 3), round(b.raw.mean(), 3))
res["aspect 2.4"].to_csv("/tmp/e8_on.csv", index=False); res["aspect OFF"].to_csv("/tmp/e8_off.csv", index=False)
