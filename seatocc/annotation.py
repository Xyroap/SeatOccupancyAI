"""Ground-truth occupancy annotation: schema, validation and a Jupyter annotator.

Operational state definitions (decided BEFORE any annotation or evaluation)
--------------------------------------------------------------------------
visible_state — what can be observed in THIS frame:
  OCCUPIED : a person's weight rests on the seat (hips/thighs on the seat pan),
             directly visible or unambiguously implied by visible body parts
             (e.g. torso upright above the seat, legs under the table).
  EMPTY    : enough of the seat is visible to see that nobody rests on it.
             People standing next to it, walking past it, or whose body parts
             merely project over the seat polygon in image space (perspective)
             are still EMPTY.
  OCCLUDED : an identifiable foreground object/person blocks the line of sight
             so that occupancy cannot be read off this frame directly.
             It is an *observability* state, caused by something we can name.
  UNKNOWN  : evidence is insufficient for any other reason: seat too small /
             blurred, covered by a video-player overlay or watermark, or the
             annotator cannot decide.
underlying_occupancy — the true physical occupancy (EMPTY / OCCUPIED / NA),
  which the annotator may infer from neighbouring frames when the frame itself
  is OCCLUDED. NA only when even temporal context cannot resolve it.
  Binary occupancy metrics use underlying_occupancy; state metrics use
  visible_state.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import pandas as pd

VISIBLE_STATES = ["EMPTY", "OCCUPIED", "OCCLUDED", "UNKNOWN"]
UNDERLYING = ["EMPTY", "OCCUPIED", "NA"]
OCCLUSION = ["none", "partial", "heavy"]
BEHAVIOR = ["none", "seated", "standing_near", "walking_through", "bending",
            "adjacent_overlap", "passing_in_front"]
COLUMNS = ["frame_idx", "time_s", "seat_id", "visible_state", "underlying_occupancy",
           "occlusion", "behavior", "annotator", "verified", "notes", "updated_at"]


def empty_table() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def load_annotations(path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return empty_table()
    df = pd.read_csv(p, dtype={"seat_id": str, "notes": str},
                     keep_default_na=False, na_values=[""])  # "NA" is a valid underlying_occupancy value
    df["notes"] = df["notes"].fillna("")
    return df


def validate(df: pd.DataFrame) -> list[str]:
    errs = []
    for col, allowed in [("visible_state", VISIBLE_STATES), ("underlying_occupancy", UNDERLYING),
                         ("occlusion", OCCLUSION), ("behavior", BEHAVIOR)]:
        bad = df.loc[~df[col].isin(allowed), col]
        if len(bad):
            errs.append(f"{col}: invalid values {sorted(set(bad))}")
    dup = df.duplicated(["frame_idx", "seat_id"]).sum()
    if dup:
        errs.append(f"{dup} duplicated (frame_idx, seat_id) rows")
    # logical consistency
    c = df[(df.visible_state == "OCCUPIED") & (df.underlying_occupancy != "OCCUPIED")]
    if len(c):
        errs.append(f"{len(c)} rows visible OCCUPIED but underlying != OCCUPIED")
    c = df[(df.visible_state == "EMPTY") & (df.underlying_occupancy != "EMPTY")]
    if len(c):
        errs.append(f"{len(c)} rows visible EMPTY but underlying != EMPTY")
    return errs


def upsert(df: pd.DataFrame, row: dict) -> pd.DataFrame:
    row = {**row, "updated_at": _dt.datetime.now().isoformat(timespec="seconds")}
    m = (df.frame_idx == row["frame_idx"]) & (df.seat_id == row["seat_id"])
    df = df.loc[~m]
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values(
        ["frame_idx", "seat_id"]).reset_index(drop=True)


def save_annotations(df: pd.DataFrame, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(p, index=False)
    return p


class Annotator:
    """ipywidgets annotation UI.

    Shows the selected sampled frame with all seat polygons plus a zoomed crop
    of the selected seat; lets the annotator set the labels and saves straight
    to CSV (so a session can be resumed at any time).
    """

    def __init__(self, video_path, frames: list[int], timestamps, seatmap, csv_path,
                 annotator_name="human"):
        import ipywidgets as W
        from IPython.display import display

        from .video import read_frames

        self.W, self.display = W, display
        self.frames, self.ts, self.sm = list(frames), timestamps, seatmap
        self.csv_path, self.name = csv_path, annotator_name
        self.df = load_annotations(csv_path)
        self.cache = read_frames(video_path, self.frames)

        self.w_frame = W.SelectionSlider(options=self.frames, description="frame")
        self.w_seat = W.Dropdown(options=seatmap.ids, description="seat")
        self.w_vis = W.ToggleButtons(options=VISIBLE_STATES, description="visible")
        self.w_und = W.ToggleButtons(options=UNDERLYING, description="underlying")
        self.w_occ = W.ToggleButtons(options=OCCLUSION, description="occlusion")
        self.w_beh = W.Dropdown(options=BEHAVIOR, description="behavior")
        self.w_notes = W.Text(description="notes")
        self.w_save = W.Button(description="Save & next seat", button_style="success")
        self.w_verify_frame = W.Button(description="Mark frame verified", button_style="info")
        self.w_info = W.HTML()
        self.w_img = W.Image(format="jpeg")
        self.w_crop = W.Image(format="jpeg")

        for w in (self.w_frame, self.w_seat):
            w.observe(lambda _: self.refresh(), names="value")
        self.w_save.on_click(self.save)
        self.w_verify_frame.on_click(self.verify_frame)
        self.refresh()

    def _jpeg(self, img, width):
        import cv2

        h, w = img.shape[:2]
        img = cv2.resize(img, (width, int(h * width / w)))
        return cv2.imencode(".jpg", img)[1].tobytes()

    def refresh(self):
        f, s = self.w_frame.value, self.w_seat.value
        img = self.cache[f]
        self.w_img.value = self._jpeg(self.sm.draw(img, label=True), 900)
        self.w_crop.value = self._jpeg(self.sm.crop(img, s, pad=80), 420)
        r = self.df[(self.df.frame_idx == f) & (self.df.seat_id == s)]
        if len(r):
            r = r.iloc[0]
            self.w_vis.value, self.w_und.value = r.visible_state, r.underlying_occupancy
            self.w_occ.value, self.w_beh.value = r.occlusion, r.behavior
            self.w_notes.value = str(r.notes)
            status = f"existing label by <b>{r.annotator}</b>, verified={r.verified}"
        else:
            status = "<i>no label yet</i>"
        done = self.df[self.df.frame_idx == f].seat_id.nunique()
        self.w_info.value = (f"frame {f} | t={self.ts[f]:.2f}s | seat {s} | {status} | "
                             f"{done}/{len(self.sm.ids)} seats labelled in this frame | "
                             f"total rows {len(self.df)}")

    def save(self, _=None):
        row = dict(frame_idx=self.w_frame.value, time_s=round(float(self.ts[self.w_frame.value]), 3),
                   seat_id=self.w_seat.value, visible_state=self.w_vis.value,
                   underlying_occupancy=self.w_und.value, occlusion=self.w_occ.value,
                   behavior=self.w_beh.value, annotator=self.name, verified=True,
                   notes=self.w_notes.value)
        self.df = upsert(self.df, row)
        save_annotations(self.df, self.csv_path)
        ids = self.sm.ids
        i = ids.index(self.w_seat.value)
        if i + 1 < len(ids):
            self.w_seat.value = ids[i + 1]
        else:
            self.refresh()

    def verify_frame(self, _=None):
        """Accept every existing (e.g. draft) label in this frame as human-verified."""
        m = (self.df.frame_idx == self.w_frame.value) & (self.df.annotator.astype(str) != self.name)
        self.df.loc[m, "annotator"] = self.df.loc[m, "annotator"].astype(str).str.replace(
            "_draft", "", regex=False) + f"+{self.name}"
        self.df.loc[self.df.frame_idx == self.w_frame.value, "verified"] = True
        save_annotations(self.df, self.csv_path)
        self.refresh()

    def show(self):
        W = self.W
        self.display(W.VBox([
            self.w_info,
            W.HBox([self.w_img, self.w_crop]),
            W.HBox([self.w_frame, self.w_seat]),
            self.w_vis, self.w_und, self.w_occ,
            W.HBox([self.w_beh, self.w_notes]),
            W.HBox([self.w_save, self.w_verify_frame]),
        ]))
