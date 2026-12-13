"""SeatOccupancyAI - people-per-table prototype (v1 web UI). A thin wrapper over seatocc/ and app/run_tables.py.
Run:  streamlit run app/streamlit_app.py
All parameters come from configs/pipeline.yaml. No performance numbers are written here."""
import json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "app"))

import cv2, pandas as pd, streamlit as st, yaml
from PIL import Image, ImageDraw
from zone_editor import scale_click, close_polygon, overlap_warnings, to_json, from_json, capacities_from_json
from run_tables import process

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except Exception:  # component missing: fall back to numeric entry
    streamlit_image_coordinates = None

DEFAULT_VIDEO = ROOT / "dataset/videos/mixkit_restaurant_4385_720p.mp4"
DEFAULT_ZONES = ROOT / "dataset/seat_maps/table_zones_mixkit_restaurant_4385_v1.json"
SHOW_W = 960
COLORS = [(230, 60, 60), (60, 160, 230), (60, 200, 90), (240, 180, 40), (170, 90, 220), (40, 200, 200)]

st.set_page_config(page_title="SeatOccupancyAI", layout="wide")
st.title("SeatOccupancyAI - people per table")
st.warning("PROTOTYPE - NOT VALIDATED. Parameters are provisional and no accuracy claim is made until the sealed test (Phase 7).")

cfg = yaml.safe_load(open(ROOT / "configs/pipeline.yaml"))
with st.sidebar:
    st.header("Parameters (read-only)")
    st.caption(f"from configs/pipeline.yaml - status: {cfg.get('status', '?')}")
    st.json({k: cfg[k] for k in cfg if k != "status"}, expanded=False)
    st.caption("Change them in the YAML file, not here, so every run stays reproducible.")

S = st.session_state
S.setdefault("tables", {}); S.setdefault("caps", {}); S.setdefault("points", []); S.setdefault("ckey", 0); S.setdefault("result", None); S.setdefault("last_click", None)

# ---- 1. video source
st.header("1. Video")
up = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
st.caption("Big files: if the app runs on this same computer, paste the file path below instead of uploading (instant). Upload speed is limited by the network when the app runs elsewhere.")
path_in = st.text_input("...or a path on this machine", str(DEFAULT_VIDEO))
if up is not None:
    tmp = Path(tempfile.gettempdir()) / f"upload_{up.name}"
    if not tmp.exists() or tmp.stat().st_size != up.size:
        with st.spinner(f"Saving upload ({up.size / 1e6:.0f} MB)..."): tmp.write_bytes(up.getbuffer())
    video = str(tmp)
else:
    video = path_in
if not Path(video).exists():
    st.error("Video not found."); st.stop()
cap = cv2.VideoCapture(video); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W = int(cap.get(3)); H = int(cap.get(4)); cap.release()
if N <= 0 or W <= 0:
    st.error("Cannot read this video."); st.stop()
if S.get("video_id") != video:  # new video -> reset zones
    S.update(video_id=video, tables={}, points=[], result=None, ckey=S["ckey"] + 1)
st.caption(f"{W}x{H}, {N} frames")
fi = st.slider("Reference frame (use one where the view is clear)", 0, N - 1, 0)
cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, bgr = cap.read(); cap.release()
if not ok:
    st.error("Cannot read that frame."); st.stop()

# ---- 2. zones
st.header("2. Table zones")
c1, c2 = st.columns([3, 1])
with c2:
    zf = st.file_uploader("Load zones JSON", type=["json"], key="zload")
    if zf is not None and S.get("zload_name") != zf.name:
        try:
            d = json.load(zf); fs = d.get("meta", {}).get("frame_size")
            if fs and list(fs) != [W, H]: st.error(f"Zones are for {fs}, video is {[W, H]}.")
            else: S.tables = from_json(d); S.caps = capacities_from_json(d); S.zload_name = zf.name; S.points = []; S.ckey += 1
        except Exception as e: st.error(f"Bad zones file: {e}")
    if st.button("Load the draft restaurant zones") and DEFAULT_ZONES.exists():
        d = json.load(open(DEFAULT_ZONES))
        if list(d["meta"]["frame_size"]) == [W, H]: S.tables = from_json(d); S.caps = capacities_from_json(d); S.points = []; S.ckey += 1
        else: st.error("The draft zones are for a different frame size.")
    name = st.text_input("Name of the table being drawn", f"T{len(S.tables) + 1}")
    if st.button("Undo last point") and S.points: S.points.pop(); S.ckey += 1
    if st.button("Close polygon (save table)"):
        okp, msg = close_polygon(S.points, (W, H))
        if not okp: st.error(msg)
        elif not name.strip() or name in S.tables: st.error("Give a new, non-empty table name.")
        else: S.tables[name] = [list(p) for p in S.points]; S.points = []; S.ckey += 1; st.rerun()
    if S.tables:
        rm = st.selectbox("Delete a table", [""] + list(S.tables))
        if rm and st.button(f"Delete {rm}"): S.tables.pop(rm); S.ckey += 1; st.rerun()

canvas = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(canvas, "RGBA")
for (k, poly), c in zip(S.tables.items(), COLORS * 4):
    dr.polygon([tuple(p) for p in poly], fill=c + (60,), outline=c + (255,)); dr.text((poly[0][0] + 4, poly[0][1] + 4), k, fill=(255, 255, 255, 255))
for i, p in enumerate(S.points):
    dr.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=(255, 255, 0, 255))
    if i: dr.line([tuple(S.points[i - 1]), tuple(p)], fill=(255, 255, 0, 255), width=2)
with c1:
    st.caption("Click on the frame to add polygon points for the table area (where seated people's hips fall).")
    if streamlit_image_coordinates is not None:
        click = streamlit_image_coordinates(canvas, width=SHOW_W, key=f"img{S['ckey']}")
        if click and click != S.last_click:
            S.last_click = click
            S.points.append(list(scale_click(click["x"], click["y"], click["width"], click["height"], W, H))); S.ckey += 1; st.rerun()
    else:
        st.image(canvas, width=SHOW_W); st.info("Click component not installed; enter points as x,y below.")
        txt = st.text_input("Add point x,y")
        if st.button("Add point") and txt.count(",") == 1:
            x, y = (int(float(v)) for v in txt.split(",")); S.points.append([x, y])

for w in overlap_warnings(S.tables): st.warning(w)
if S.tables:
    st.subheader("Seats per table (optional, shows free seats)")
    st.caption("Number of seats at each table. Leave 0 to skip; free seats are shown only when every table has a value.")
    cc_ = st.columns(min(len(S.tables), 6))
    for j, k in enumerate(list(S.tables)): S.caps[k] = int(cc_[j % len(cc_)].number_input(k, 0, 20, int(S.caps.get(k, 0)), key=f"cap_{k}_{S['ckey']}"))
    S.caps = {k: v for k, v in S.caps.items() if k in S.tables}
if S.tables:
    st.download_button("Download zones JSON", json.dumps(to_json(S.tables, (W, H), video=Path(video).name, capacities={k: v for k, v in S.caps.items() if v}), indent=1), "table_zones.json", "application/json")

# ---- 3. run
st.header("3. Run")
maxf = st.number_input("Limit to the first N frames (0 = whole video)", 0, N, 0, step=30)
if st.button("Count people per table", type="primary", disabled=not S.tables):
    bar = st.progress(0.0, text="starting")
    out = Path(tempfile.mkdtemp(prefix="seatocc_"))
    try:
        S.result = process(video, to_json(S.tables, (W, H), video=Path(video).name, capacities={k: v for k, v in S.caps.items() if v}), cfg, out, int(maxf) or None, lambda f, t: bar.progress(min(max(f, 0.0), 1.0), text=t))
    except SystemExit as e:
        S.result = None; st.error(f"Stopped: {e}")
    bar.empty()

# ---- 4. results
r = S.result
if r:
    st.header("4. Results")
    if r.get("camera_moved"):
        st.error(f"The view moved (max shift {r['max_camera_shift_px']:.1f}px). Zones are probably wrong; redraw them.")
    st.video(r["files"]["video"])
    df = pd.read_csv(r["files"]["counts"])
    cols = st.columns(max(len(r["final_counts"]), 1))
    for col, (k, v) in zip(cols, r["final_counts"].items()): col.metric(f"{k} (last frame)", v, help=f"peak {r['peak_counts'][k]}")
    if "total_seats" in r:
        a, b, c3 = st.columns(3); a.metric("Total seats", r["total_seats"]); b.metric("Free seats (last frame)", r["total_free_seats_last_frame"]); c3.metric("Seats used", r["total_seats"] - r["total_free_seats_last_frame"])
        if df.get("over_capacity", pd.Series([False])).any(): st.warning("Some frames count more people than the seats you entered (extra people standing/waiting, a wrong capacity, or a wrong zone).")
    st.line_chart(df.pivot(index="time_s", columns="table_id", values="count"))
    st.caption("time_s is clip time. For time-lapse footage this is not real time.")
    st.download_button("Download counts CSV", df.to_csv(index=False), "counts.csv", "text/csv")
    st.download_button("Download summary JSON", open(r["files"]["summary"]).read(), "summary.json", "application/json")
