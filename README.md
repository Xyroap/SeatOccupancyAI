# SeatOccupancyAI

Seat Occupancy Detection Using Deep Learning and Spatial-Temporal Analysis of CCTV Video. COMP6826001 Final Project.

## Status
See `docs/LEDGER.md`. Phases 0-9 are implemented and executed as a **prototype** (Phase 7 is a preliminary evaluation: all labelled data are exposed, see `docs/DATA_EXPOSURE.md`); Phase 10 app prototype (CLI + Streamlit) exists; Phase 11 report is not written yet. Seat polygons and GT labels are **AI-drafted and await human verification**.

## Setup
```bash
pip install -r requirements.txt
# weights (Ultralytics GitHub release v8.4.0)
mkdir -p models/pretrained && cd models/pretrained
for m in yolo26n yolo26s yolo26x; do curl -L -O https://github.com/ultralytics/assets/releases/download/v8.4.0/$m.pt; done
cd ../..
# video
cp /path/to/test_image_3.mp4 dataset/videos/
```
`ffmpeg`/`ffprobe` must be on PATH.

## Run (in order, from `notebooks/`)
1. `01_Dataset_Audit.ipynb`: metadata, loop/duplicate detection, overlay, seat map, GT schema + annotator, splits (~1 min CPU)
2. `02_Baseline_Detection.ipynb`: BASE-001 (~3 min CPU, mostly the YOLO26x reference)

To verify labels: in NB01 set `RUN_ANNOTATOR = True` and run Section 8 in live Jupyter (`pip install ipywidgets`).

## Layout
`seatocc/` holds the shared library used by notebooks and app (config, video, geometry, annotation, detection, features, metrics, experiments). `configs/` holds the single source of truth for paths and settings plus generated audit/splits. `outputs/experiments/<ID>/<timestamp>/` holds non-overwriting runs; the ledger is in `outputs/experiments/experiment_ledger.csv`.

## Data licensing
`test_image_3.mp4` is a screen recording of a watermarked Shutterstock preview (ID 1083457837). Use it for internal academic work only and do not redistribute it.


## Multiple scenes
`configs/project.yaml` has a `scenes:` registry (role, video, audit, seat map, annotations per scene). Put the extra videos in `dataset/videos/` (`mixkit_restaurant_4385_720p.mp4`, `mixkit_office_914_720p.mp4`; not included in the zip). `seatocc.scenes.build_scene_splits()` writes `configs/scene_splits.json` and fails if a held-out scene leaks into train/val. Run order: 01 -> 02 -> 03. Mixkit licence type must be re-checked on each clip page.


## App (v0 prototype)
`python app/run_tables.py --video <video.mp4> --zones <zones.json> --out outputs/app` writes an annotated video, a per-frame CSV of people per table and a summary JSON. Zones: see `dataset/seat_maps/table_zones_mixkit_restaurant_4385_v1.json` for the format (polygons in original-resolution pixels; the file records the frame size it was drawn for). Parameters: `configs/pipeline.yaml` (provisional). Not validated until Phase 7.

Web UI (draw zones by clicking, then run): `pip install streamlit streamlit-image-coordinates` then `streamlit run app/streamlit_app.py`. Prototype, not validated. Table zones can carry a seat `capacity`; the app then reports free seats per table and in total. Standing/walking people are excluded by a posture cue (`counting.max_aspect`, see docs/LEDGER.md OCC-E8c).


## What is not in this repository
Videos, extracted training frames and model weights are excluded on purpose (licences, people on camera, size). See `dataset/videos/README.md` for the exact files and names to place back. Labels, seat maps, zones, configs, code, notebooks (with outputs), the ledger and the experiment metrics are included.
Note: notebook outputs contain frames from the source videos (one carries a stock-footage watermark), so keep the repository **private** unless you have the right to publish those frames.
