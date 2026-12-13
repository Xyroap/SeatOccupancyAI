# Phase 7-9 protocol (final project, declared before any Phase 7 number is computed)

**Purpose.** Freeze the pipeline using development data only, then measure it once on all labelled data, with every exposure disclosed. Not a confirmatory test.

## Step A - detector choice (development rows only)
Candidates: pretrained YOLO26n (current) and pretrained YOLO26s. Data: pilot GT frames <= 434 (25 frames x 13 seat regions + 2 controls), seat rule R4 (hip inside polygon), conf 0.25, NMS IoU 0.5, imgsz 640.
**Rule:** choose YOLO26s if its dev F1 >= n's F1 - 0.02 AND its CPU speed >= 5 frames/s; otherwise keep n. (Fine-tuned TRN-E1/E2 weights are not candidates: they did not beat the pretrained model.)
Disclosure: the student/assistant already knew that s beat n on the restaurant clip; the rule above uses only the dev rows.

## Step B - freeze
After step A, `configs/pipeline_frozen.yaml` is written (status FROZEN) and its SHA-256 recorded in the Phase 7 output. Parameters already declared earlier: hip_frac 0.65, confirm_s 0.5, release_s 2.0, decision_conf 0.25, nms_iou 0.5, max_aspect 2.4 (chosen on pilot dev, OCC-E8c), require_still false. **No parameter changes after step B.**

## Step C - evaluation (preliminary, exposed data)
1. **Seat level, pilot (34 GT frames, 15 regions incl. 2 controls)**: precision, recall, F1, FPR; controls reported separately (passers-by / standing). Reported for dev frames (<=434) and the 7 exposed test frames separately.
2. **Table level, restaurant (T2-T4, 156 table-frames)**: exact-count accuracy, MAE, bias, free-table accuracy, for raw and smoothed counts.
3. **Comparisons (paired bootstrap over frames, 1000 resamples, 95% interval):** frozen pipeline vs the naive baseline (YOLO26n, no posture cue, hip rule, no smoothing).
4. Speed: frames/s on this CPU (2 threads).

## Phase 8 - hard negatives and robustness (same frozen pipeline, nothing re-tuned)
Controls (aisle, standing), posture-cue on/off, perturbations (brightness 0.6/1.4, Gaussian blur, 50% downscale, JPEG q30), decision-threshold sensitivity (diagnostic only), synthetic camera shift of 5/12/30 px to test the warning, failure-case gallery. Findings that are bad are kept.

## Phase 9 - one end-to-end notebook
Video + zones (+ capacities) -> counts per table -> free seats per table and total -> annotated video, CSV, summary. Includes the lecturer's two requests (passers-by excluded by the posture cue; free seats per video) and a limitations section.

## What would still be needed for a confirmatory result
The student's own recordings with human-verified labels, evaluated once.

## Deviation noted after the run
The protocol said 'pilot (34 GT frames)'. Phase 7 actually evaluated the 32 GT frames that belong to a split (21 train, 4 val, 7 test); the 2 gap frames (374, 449) are in no split and were excluded by construction. Phase 8 uses all 34. Results are unchanged by the label correction.
