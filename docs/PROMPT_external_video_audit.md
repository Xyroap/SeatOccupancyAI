# PROMPT: Video Dataset Audit for SeatOccupancyAI

> Copy everything below this line into the other AI, together with the video file(s).

---

## Role and context

You are auditing additional videos for **SeatOccupancyAI**, an academic Deep Learning project (course COMP6826001) that detects whether individual seats in fixed-camera video are **occupied**. It does this with a YOLO person detector, seat polygons, and temporal state logic.

The project already has one pilot video. Its audit found problems that you **must check for in every new video**:
- variable frame rate (frame index ≠ time);
- the clip loops, so duplicated frames would leak between train and test;
- browser player overlay and watermark burned into frames;
- **no real occupancy transitions** (nobody sits down or leaves). This is the main gap the new videos should fill.

Your job is to audit each provided video and produce **machine-readable files in the exact formats below**, plus a short report. The files will be merged into an existing codebase, so field names and structures must match exactly.

## Integrity rules (mandatory)

1. Do not fabricate any measurement, label, or observation. If you cannot run code, say so explicitly and mark the affected fields `null` with a reason.
2. Report only what you actually measured or saw. Clearly separate **measured** (code output), **observed** (visual inspection), and **assumed**.
3. Never create ground-truth labels from a person detector's output. Labels must come from visual inspection of frames.
4. All labels and seat polygons you create are drafts: write `"annotator": "<your model name>_draft"` and `verified=False`. A human will verify them later.
5. Do not modify or re-encode the original video files. Work on copies.
6. If a video is unsuitable, say so and explain why. Do not force it into the project.

## Videos to audit

For each video I will give the file plus: source URL, clip title, and license name. Expected file names follow `source_description_id_resolution.mp4`, e.g. `mixkit_restaurant_4385_1080p.mp4`, `mixkit_office_914_1080p.mp4`.

Use a short **video key** per video (e.g. `mixkit_restaurant_4385`) and a **seat-ID prefix** so IDs never collide across videos: restaurant → `R01, R02…`, office → `O01, O02…`, controls → `R_CTRL_AISLE`, etc.

## Audit tasks (do all, per video)

### A. Metadata and timing
- Use `ffprobe` to get codec, width, height, `r_frame_rate`, `avg_frame_rate`, `nb_frames`, duration, and container tags (title/artist/encoder).
- Use `ffprobe -show_entries frame=pts_time` to get the per-frame timestamps. Compute `fps_effective = (n-1)/(t_last - t_first)` and the min/median/max inter-frame interval. Flag variable frame rate if max/min interval > 1.5.
- Count frames by actually decoding (OpenCV `read()` loop). Compare with `nb_frames`.

### B. Camera motion (is it really a fixed camera?)
- Estimate global motion between consecutive frames, e.g. ORB features + `cv2.estimateAffinePartial2D`, or phase correlation on grayscale. Report median and max translation (px), rotation, and scale change.
- Verdict: `static` (median shift < 1 px and no drift), `nearly_static` (small jitter, can be stabilised), or `moving` (pan/zoom/dolly). A moving camera is **not usable** with fixed seat polygons unless it is moving only in clearly separable segments; report those segments.

### C. Time-lapse / speed check
- Many stock clips are time-lapse. Judge from: unnaturally fast walking, jumpy motion, clocks or shadows changing fast, motion blur patterns, page tags, or a very low effective fps of real time.
- Report `timelapse: true/false/uncertain` and, if possible, an **estimated speed factor** (e.g. a person walking ~1.3 m/s covers how many metres per second of video). Explain the basis. If you cannot estimate it, write `null`.

### D. Cuts, loops and duplicates
- Compute the mean absolute difference between consecutive downscaled grayscale frames; list the top spikes (possible cuts or restarts).
- For frames around each spike, find the nearest-matching frame elsewhere in the video. A constant index offset over a run of frames means **duplicated content**. Compare against a chance-level baseline (nearest *non-adjacent* frame distance within a clean segment).
- Output the unique range and duplicate segments (format below). If there are no duplicates, `duplicate_segments = []` and `unique_range = [0, n_frames]`.

### E. Overlays, watermarks, artefacts
- Check for watermarks, logos, burned-in text, UI overlays, AI-detection boxes, letterboxing, and heavy compression. Give the frame ranges and affected screen regions.

### F. Scene and seat inventory
- Describe the scene: venue type, camera height and angle (estimate), lighting, crowd density, and the visible tables and chairs.
- Define seat polygons in **original-resolution pixel coordinates** around the region where a seated person's hips/torso would appear (seat cushion + lower backrest). Include every seat that is reasonably visible, and mark small or distant ones as `"zone": "midground"`/`"background"`.
- Add 1–3 **control regions** (no seat, ground truth always EMPTY) where people walk or stand, e.g. an aisle or a standing spot near a table, `"type": "control"`.
- Validate polygons visually by drawing them on frames from the start, middle and end. Save these overlay images.
- Point out perspective hard cases: polygons that a neighbour's head or body overlaps in image space.

### G. Events and occupancy (the most important part)
- Scan the whole video and log **every occupancy event per seat**: `sit_down`, `leave`, `stand_up_return` (stands briefly, then sits again), `stand_near` (person standing at or next to a seat), `walk_past`, `bend_over`, `occluded_start`/`occluded_end` (someone or something blocks the view of the seat).
- Use frame numbers and timestamps (from PTS). Give a start and end frame for events that take time.
- Then create draft occupancy labels on a regular frame grid: `step` ≈ 0.5 s of video, plus extra frames around every logged event.

### H. Licensing
- From the source page, record the license name, whether it allows modification and use in an academic project and in a demo app, and any restrictions (e.g. identifiable people, no redistribution as stock). This is not legal advice. Note anything uncertain.

### I. Suitability verdict
For each video, state which project roles it can fill (yes/no + reason):
`detector_training`, `single_frame_occupancy_eval`, `temporal_eval` (requires real-time speed and real transitions), `hard_negative_examples`, `application_demo`.

## Operational state definitions (use exactly these)

- `visible_state`, i.e. what can be observed **in this frame**:
  - **OCCUPIED**: a person's weight rests on the seat (hips/thighs on the seat pan), directly visible or unambiguously implied by visible body parts.
  - **EMPTY**: enough of the seat is visible to see that nobody rests on it. People standing next to it, walking past, or only projecting over the polygon through perspective are still EMPTY.
  - **OCCLUDED**: an identifiable foreground object or person blocks the view, so occupancy cannot be read from this frame.
  - **UNKNOWN**: insufficient evidence for any other reason (too small, blurred, overlay, cannot decide).
- `underlying_occupancy` is the physical truth: `EMPTY`, `OCCUPIED`, or `NA`. It may be inferred from neighbouring frames when the frame is OCCLUDED. OCCUPIED requires underlying OCCUPIED, and EMPTY requires underlying EMPTY.
- `occlusion`: `none` | `partial` | `heavy`
- `behavior`: `none` | `seated` | `standing_near` | `walking_through` | `bending` | `adjacent_overlap` | `passing_in_front`

## Required output files (exact formats)

Put everything for one video under `audit_<video_key>/`:

**1. `video_audit_<video_key>.json`**
```json
{
  "video": "dataset/videos/<file>.mp4",
  "width": 1920, "height": 1080,
  "n_frames": 0, "duration_s": 0.0, "pts_span_s": 0.0,
  "fps_nominal": 0.0, "fps_avg_container": 0.0, "fps_effective": 0.0,
  "variable_frame_rate": false,
  "timestamps_s": [0.0, 0.0417],
  "unique_range": [0, 0],
  "duplicate_segments": [{"start": 0, "stop": 0, "offset": 0.0, "replays": [0, 0], "n_frames": 0, "outlier_frames": 0}],
  "overlay_frames": null, "overlay_mask": null,
  "source_title": "", "recorder": "",
  "watermark": "none | description",
  "camera_motion": {"verdict": "static|nearly_static|moving", "median_shift_px": 0.0, "max_shift_px": 0.0, "moving_segments": []},
  "timelapse": {"is_timelapse": "true|false|uncertain", "speed_factor": null, "basis": ""},
  "license": {"name": "", "source_url": "", "notes": ""}
}
```
`stop` values and `unique_range[1]` are exclusive. `timestamps_s` must contain one entry per decoded frame.

**2. `seat_map_<video_key>_v1.json`**
```json
{
  "meta": {"video": "dataset/videos/<file>.mp4", "frame_size": [1920, 1080], "drafted_on_frame": 0, "status": "DRAFT - needs human validation"},
  "seats": {
    "R01": {"poly": [[x, y], [x, y], [x, y], [x, y]], "type": "seat", "zone": "foreground", "note": "short description"},
    "R_CTRL_AISLE": {"poly": [[x, y], [x, y], [x, y], [x, y]], "type": "control", "zone": "midground", "note": "walkway; GT always EMPTY"}
  }
}
```

**3. `events_<video_key>.csv`**, with columns:
`seat_id,event,frame_start,frame_end,time_start_s,time_end_s,confidence,notes`
(`confidence` = `high|medium|low`, i.e. how sure you are from visual inspection.)

**4. `draft_label_spec_<video_key>.json`** (compact labels: per-seat defaults + exceptions)
```json
{
  "_provenance": "AI-assisted DRAFT labels from visual inspection, no detector used. verified=False.",
  "frames": {"start": 0, "stop": 0, "step": 12},
  "extra_frames": [],
  "defaults": {
    "R01": {"visible_state": "EMPTY", "underlying_occupancy": "EMPTY", "occlusion": "none", "behavior": "none", "notes": ""}
  },
  "exceptions": [
    {"seat_id": "R01", "frames": [120, 132, 144], "visible_state": "OCCUPIED", "underlying_occupancy": "OCCUPIED", "behavior": "seated", "notes": "sat down at ~frame 110"}
  ]
}
```
Every frame in `frames` and `extra_frames` must lie inside `unique_range`.

**5. `occupancy_gt_<video_key>.csv`**: the spec expanded to one row per (frame, seat), with columns in this exact order:
`frame_idx,time_s,seat_id,visible_state,underlying_occupancy,occlusion,behavior,annotator,verified,notes,updated_at`
(`verified` = `False`, `updated_at` = `draft`.)

**6. Images:** `seat_map_overlay_<frame>.jpg` (start, middle, end), `representative_frames.jpg`, `frame_diff.png`, `camera_motion.png`, and crop strips per seat over time if you can make them.

**7. `AUDIT_REPORT_<video_key>.md`**, containing:
- summary table: property, measured value, method;
- findings (camera, time-lapse, duplicates, overlays) with evidence;
- seat inventory and hard cases;
- event summary: number of `sit_down`/`leave` events per seat, total real transitions;
- suitability verdict per role (Section I);
- limitations and open questions for the human;
- a list of everything that is a draft and needs human verification;
- the exact code you ran (or a statement that no code was run).

## Final answer format

End with a short summary per video:
`video_key | static? | timelapse? (factor) | unique frames | #seats | #controls | #real transitions | usable for: … | main risks`
Then list the questions the human must answer.
