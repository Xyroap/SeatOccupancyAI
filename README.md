# SeatOccupancyAI

**Counting how many people sit at each table (and how many seats are still free) from CCTV-style video, using a deep-learning person detector plus spatial-temporal rules.**
COMP6826001 Deep Learning, final project. Prototype; results are preliminary (see [Evidence status](#evidence-status-read-this-first)).

| | |
|---|---|
| **Input** | a video + a JSON file with table zones (polygons drawn on one frame) and, optionally, the number of seats per table |
| **Output** | people per table over time, free seats per table and in total, an annotated video, a CSV and a JSON summary |
| **Detector** | pretrained YOLO26s (person class), run on CPU |
| **Rules** | hip point inside a table zone, standing/walking bodies excluded by a posture cue, temporal smoothing (confirm 0.5 s / release 2.0 s) |
| **Interfaces** | one end-to-end notebook, a command-line tool, and a Streamlit web app where you draw the zones by clicking |

## Evidence status (read this first)
- **Every labelled frame set has already been looked at** (see [`docs/DATA_EXPOSURE.md`](docs/DATA_EXPOSURE.md)), so no number below is a confirmatory test. They show how the frozen pipeline behaves on the data we have.
- **Labels are AI-assisted drafts**, not human-verified. Seat polygons and table zones were drafted by an AI and corrected once by the student.
- The data are one cafe clip (pilot, real time), one restaurant clip (time-lapse, held-out scene) and one unlabeled office clip. A confirmatory result needs the author's own recordings with human-verified labels, evaluated once with the frozen configuration. That is the main remaining work.
- Negative results are kept in the ledger and summarised below.

## Data
| Scene | Clip type | Role | Occupancy labels (AI-draft) | Used for |
|---|---|---|---|---|
| Pilot cafe (`test_image_3`) | real time, 601 frames | development + pilot evaluation | **34 labelled frames**, 510 seat-rows (15 regions incl. 2 labelled-empty controls): 21 train, 4 val, 7 test, **2 gap frames** kept out of every split to avoid temporal leakage | rules, thresholds, pseudo-label training frames |
| Restaurant (Mixkit 4385) | time-lapse | held-out scene | **54 labelled frames**, 594 seat-rows (12 marked NA = not visible) | held-out evaluation (exposed) |
| Office (Mixkit 914) | office | detector-only | **no occupancy labels** | only person-box pseudo-labels from the YOLO26x teacher (99 frames), used for detector fine-tuning; not ground truth, not human-verified |

Total occupancy ground truth: **88 labelled frames** (34 + 54) from two scenes. Pseudo-labels (boxes) are a different thing from the occupancy labels: they say where people are, not which seat is occupied, and they come from a model, not a person.
Phase 7 on the pilot uses the 32 frames that belong to a split (the 2 gap frames are excluded there); Phase 8 uses all 34.

## How it works
```
video -> frames -> YOLO26s person boxes (conf >= 0.25, NMS IoU 0.5)
      -> drop standing/walking bodies  (box height / width > 2.4)
      -> hip point = 65% down the box; inside a table zone?
      -> people per table per frame
      -> temporal smoothing: a count must hold 0.5 s to rise, 2.0 s to fall
      -> free seats = capacity - people (per table and total)
```
Counting is **by table zone**, so it says how many seats are used, not which chair. Capacity is typed in by the user, not detected.

## Results
All numbers are read from the saved metrics files in `outputs/experiments/` (run folders named in the ledger); nothing here is typed by hand. Ground truth: AI-draft labels. Frames are strongly correlated, so intervals are wide.

### 1. Did our own training help? No.
The detector was fine-tuned twice on 201 teacher pseudo-labelled frames (YOLO26x@1280 as teacher; the restaurant scene never used for training). Held-out restaurant, seat-level hip rule, confidence 0.25:

| Detector (restaurant, seat level) | Precision | Recall | F1 | FPR | Persons/frame |
|---|---|---|---|---|---|
| n pretrained | 0.861 | 0.526 | 0.653 | 0.049 | 4.9 |
| s pretrained | 0.863 | 0.654 | 0.744 | 0.059 | 5.8 |
| s fine-tuned (TRN-E2) | 0.895 | 0.403 | 0.556 | 0.027 | 4.8 |
| n fine-tuned (TRN-E1) | 0.854 | 0.526 | 0.651 | 0.051 | 6.0 |

Paired bootstrap over frames, F1 difference (95% interval): fine-tuned s minus pretrained s **-0.194 [-0.273, -0.112]**; pretrained s minus pretrained n **+0.092 [+0.038, +0.149]**.
- **TRN-E1** (YOLO26n, backbone frozen, 12 epochs): no change from pretrained.
- **TRN-E2** (YOLO26s, all layers trained, 30 epochs, trained on the author's GPU): **worse** than the pretrained model it started from (lower recall; the model became less confident).
- Diagnosis (`scripts/diag_trn_e2.py`): the training frames contain many small people (49% of boxes under 12% of image height) while the restaurant has few (3%). This fits the result but is **not a proven cause**. Next step: human-corrected labels.
- Consequence: the final detector is the **pretrained** YOLO26s, chosen by a rule written before the comparison, on development frames only.

### 2. Frozen pipeline vs a naive baseline (Phase 7, preliminary)
Baseline = YOLO26n, no posture cue, raw counts. Frozen pipeline = [`configs/pipeline_frozen.yaml`](configs/pipeline_frozen.yaml).

| Pipeline (pilot, 32 frames) | Precision | Recall | F1 | FPR | Aisle control FP | Standing control FP |
|---|---|---|---|---|---|---|
| frozen (s) | 0.994 | 0.772 | 0.869 | 0.005 | 0.000 | 0.000 |
| baseline (n) | 0.959 | 0.732 | 0.830 | 0.036 | 0.438 | 1.000 |

Pilot seat F1, frozen minus baseline: **+0.031 [-0.011, +0.077]** (interval includes 0, so an overall accuracy gain is **not demonstrated**). The clear gain is on the two labelled-empty controls (people walking or standing in the aisle), but the posture threshold was chosen on the same scene's development frames, so that is a development result, not independent evidence.

| Method (restaurant, T2-T4, 156 table-frames) | Exact count | MAE | Bias | Free-table acc. |
|---|---|---|---|---|
| frozen (s, posture, smoothed) | 0.744 | 0.314 | 0.250 | 0.795 |
| frozen raw (no smoothing) | 0.731 | 0.333 | 0.013 | 0.891 |
| baseline (n, raw) | 0.737 | 0.314 | -0.083 | 0.917 |

Restaurant exact-count accuracy, frozen smoothed minus baseline raw: **+0.000 [-0.096, +0.102]** (no difference). On this time-lapse clip the 2-second release hold increases over-counting (bias +0.25).
Detector-only speed on 2 CPU threads: frozen 7.8 frames/s, baseline 17.2 frames/s.

### 3. Passers-by and standing people (lecturer request 1)
- A **motion ("settled") filter** was built and tested: it did **not** work. In the real-time pilot clip, people in the aisle and standing controls are as still as seated guests (median 1-second hip movement 0.02 vs 0.04 box-heights), so stillness cannot separate them; recall dropped 15-19 points while false positives barely moved. On the time-lapse restaurant clip it removed almost every true seated person. It stays in the code but is **off** (OCC-E8).
- A **posture cue** works on the pilot: standing/walking boxes have height/width about 3.1 (min 1.89), seated-occupied boxes 1.0-1.9. A cut at 2.4 keeps 98% of seated rows and drops 97% of control rows on the development frames. Limits: it depends on camera angle, and a standing person cut by the frame edge or hidden by a table can look seated.

### 4. Free seats per table and per video (lecturer request 2)
Add `capacity` to each table in the zones JSON (or type it in the app). The video shows e.g. `T2: 1/2 seats - 1 free` plus a `TOTAL` line; the CSV and summary carry `capacity`, `free_seats`, `over_capacity`. Free seats are reported only when every table has a capacity.

### 5. Robustness (Phase 8, frozen pipeline, nothing re-tuned)
| Condition | Seat F1 (pilot) | Aisle FP | Standing FP | Table exact (restaurant) |
|---|---|---|---|---|
| original | 0.870 | 0.00 | 0.00 | 0.731 |
| dark x0.6 | 0.873 | 0.00 | 0.00 | 0.712 |
| bright x1.4 | 0.909 | 0.00 | 0.00 | 0.744 |
| blur sigma 3 | 0.744 | 0.00 | 0.00 | 0.712 |
| half resolution | 0.865 | 0.00 | 0.00 | 0.744 |
| JPEG q25 | 0.857 | 0.00 | 0.00 | 0.654 |

Blur and heavy compression hurt most. In the pilot almost all seat errors are false negatives on distant seats (small people).

Sensitivity of the frozen choices (diagnostic only; nothing was selected from it):

| Setting (diagnostic only) | Seat F1 | Aisle FP | Standing FP | Table exact |
|---|---|---|---|---|
| decision_conf 0.15 | 0.939 | 0.00 | 0.00 | 0.686 |
| decision_conf 0.25 | 0.870 | 0.00 | 0.00 | 0.731 |
| decision_conf 0.35 | 0.681 | 0.00 | 0.00 | 0.731 |
| decision_conf 0.5 | 0.566 | 0.00 | 0.00 | 0.679 |
| max_aspect None | 0.871 | 0.71 | 1.00 | 0.737 |
| max_aspect 3.0 | 0.873 | 0.18 | 0.00 | 0.731 |
| max_aspect 2.4 | 0.870 | 0.00 | 0.00 | 0.731 |
| max_aspect 2.0 | 0.845 | 0.00 | 0.00 | 0.699 |

Camera-shift warning (synthetic shifts on a static clip; not yet tested on a real moving camera):

| True shift (px) | Measured (px) | Warning (>12 px) |
|---|---|---|
| 0.0 | 0.4 | no |
| 3.4 | 4.3 | no |
| 6.7 | 6.9 | no |
| 13.4 | 17.1 | yes |
| 22.4 | 25.7 | yes |
| 44.7 | 55.3 | yes |

### 6. Earlier experiments (details in [`docs/LEDGER.md`](docs/LEDGER.md))
| ID | What | Result |
|---|---|---|
| BASE-001 | pretrained YOLO26n on the pilot clip | seat-level naive hip rule F1 0.752; agreement with YOLO26x AP50 0.566; small people (<100 px) mostly missed |
| BASE-002 | same detector, held-out restaurant scene | seat-level F1 0.653 (recall 0.526, FPR 0.049): the rule generalises worse than on the pilot |
| OCC-E5 | seat-evidence variants (soft hip tolerance, one-to-one assignment, logistic regression) | no variant beat the baseline under a leakage-free protocol |
| OCC-E6 | per-seat temporal state machine; people per table (T1-T4, 210 table-frames) | exact count raw 0.657, hysteresis 0.876, +hold 0.852: smoothing removes the under-count |
| OCC-E7 | table zones vs summing seats (T2-T4, 156 table-frames) | zone raw 0.737, zone smoothed 0.692, seat-sum 0.833 |
| OCC-E8 | passers-by filter (tracking + motion) | negative, off by default (see above) |

## Quick start
Requirements: Python 3.10+, `ffmpeg`/`ffprobe` on PATH, CPU is enough.
```bash
pip install -r requirements.txt
mkdir -p models/pretrained && cd models/pretrained
for m in yolo26n yolo26s yolo26x; do curl -L -O https://github.com/ultralytics/assets/releases/download/v8.4.0/$m.pt; done
cd ../..
```
Videos are **not** in this repository (licences, people on camera). Put them in `dataset/videos/` with the exact names listed in [`dataset/videos/README.md`](dataset/videos/README.md), or use your own video with your own zones.

**Command line**
```bash
python app/run_tables.py --video my_video.mp4 --zones my_zones.json --out outputs/app
```
**Web app (draw the zones by clicking)**
```bash
pip install streamlit streamlit-image-coordinates
streamlit run app/streamlit_app.py
```
Pick a frame, click the corners of each table area, close the polygon, enter the seats per table, press *Count people per table*. Draw the zone where seated people's **hips** fall (the chair area), not only the tabletop.

**Zones JSON** (pixels of the original frame; the file records the frame size and the app refuses a mismatch):
```json
{"meta": {"frame_size": [1280, 720]},
 "tables": {"T1": {"poly": [[660,195],[905,195],[915,300],[655,300]], "capacity": 2}}}
```

## Notebooks (run in order from `notebooks/`)
| # | Notebook | Content |
|---|---|---|
| 01 | `01_Dataset_Audit` | video metadata, loop/duplicate detection, seat map, label schema, splits |
| 02 | `02_Baseline_Detection` | BASE-001 pretrained baseline |
| 03 | `03_CrossScene_Baseline` | BASE-002 on the held-out scene |
| 04 | `04_TRN_E1_Finetune_Eval` | TRN-E1 fine-tuning and evaluation |
| 05 | `05_OCC_E5_Seat_Evidence` | seat-evidence variants |
| 06 | `06_OCC_E6_Temporal_Tables` | temporal state machine, people per table |
| 07 | `07_OCC_E7_Table_Zone_Counts` | table-zone counter |
| 08 | `08_TRN_E2_Train_Eval` | TRN-E2 training + evaluation (meant for a GPU laptop) |
| 09 | `09_Phase7_Frozen_Evaluation` | frozen pipeline evaluation (protocol: `docs/PHASE7_PROTOCOL.md`) |
| 10 | `10_Phase8_Robustness` | hard negatives, perturbations, camera shift, failure gallery |
| 11 | `11_Phase9_Final_Pipeline` | **the final end-to-end pipeline** (video + zones + capacity -> counts and free seats) |

## Repository layout
```
seatocc/        shared library: video, detection, features, evidence, temporal, tables, tablezone, tracking, metrics, scenes, experiments
app/            run_tables.py (CLI, process()), streamlit_app.py, zone_editor.py
configs/        pipeline_frozen.yaml (the frozen settings), pipeline.yaml (same), project.yaml (scenes), scene_splits.json
dataset/        seat maps, table zones, annotations (labels). Videos and frames are not stored here
docs/           LEDGER.md (progress + every experiment), RESEARCH_PLAN.md, DATA_EXPOSURE.md, PHASE7_PROTOCOL.md, AI_USAGE_LOG.md, audits/
notebooks/      01-11 as above
outputs/        experiments/<ID>/<timestamp>/ (config, metrics, figures; append-only, with experiment_ledger.csv), final/
scripts/        pseudo-label generation, training, diagnostics, evaluation scripts
tests/          unit tests (temporal, tables, table zones, tracking, zone editor, app smoke test)
```
Run the tests: `for t in tests/test_*.py; do python $t; done`.

## Reproducibility and honesty
- Every experiment is an append-only run folder with its config and metrics; the ledger records what was declared **before** each run. Superseded and invalid runs are marked, not deleted.
- The frozen configuration is hashed; Phases 7-9 notebooks assert the hash, so a changed config fails loudly.
- Seeds are fixed (42). Timers use the video's real timestamps (PTS), not frame counts.
- Scene-level leakage is checked by code (`check_no_leakage`): a held-out scene cannot appear in training.
- AI assistance is documented in [`docs/AI_USAGE_LOG.md`](docs/AI_USAGE_LOG.md).

## Known limitations
- Labels and zones are drafts; no human-verified ground truth yet; all labelled data exposed.
- Not tested on real-time footage recorded by the author, nor on a really moving camera.
- Small or distant people are missed (detector at 640 px). Blur and heavy compression degrade results.
- The posture cue depends on camera angle; people cut by the frame edge or hidden by a table can look seated.
- A person who is seated for less than the confirm time is not counted; the release hold over-counts for ~2 s after someone leaves.
- Free seats = capacity - people counted; not per-chair, and capacity is entered by hand.
- The time-lapse restaurant clip gives no real-time delay claim.
- CPU speed of YOLO26s is about 7.8 frames/s; real-time use needs a GPU or the nano model.

## Roadmap
1. Record the author's own real-time videos (protocol in the docs) and verify labels by hand (CVAT).
2. Re-check the posture threshold and the smoothing timers on those videos; then evaluate once with the frozen configuration.
3. Retrain with human-corrected labels (TRN-E3) and test the scale-mismatch hypothesis.
4. Optional: automatic chair counting for capacity, a tracker robust to detection flicker, a real moving-camera test.

## Data licensing
- `test_image_3.mp4` is a screen recording of a watermarked Shutterstock preview (ID 1083457837): internal academic use only, **never redistribute**.
- The restaurant and office clips are from Mixkit; check the licence type on each clip page.
- Notebook outputs contain frames from these videos. Keep the repository private unless you have the right to publish them.
- Model weights come from Ultralytics (check their licence before redistributing).
