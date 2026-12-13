# SeatOccupancyAI: Research Plan (Phase 0)

**Title:** Seat Occupancy Detection Using Deep Learning and Spatial-Temporal Analysis of CCTV Video
**Course:** COMP6826001 Deep Learning, Final Project (BINUS, 2026/2027). AI-use type: *Integrated*.

## 1. Requirements extracted from the Final Project document

| # | Requirement (source section) | Mandatory? | How this project meets it |
|---|---|---|---|
| R1 | Real-world problem with stakeholder, problem, solution, usage scenario (§4) | Yes | Restaurant/café/library operators need per-seat occupancy; detection alone over-counts (people standing or walking). |
| R2 | Dataset documentation: source, characteristics, size, labels, distribution, quality, bias, limitations (§5) | Yes | NB01 audit (VFR, loops, overlay, watermark, licensing), GT schema, distributions. |
| R3 | Data preparation incl. relevant cleaning, resizing, augmentation, train/val/test split (§5) | Yes | Duplicate-aware temporal split with gaps; resizing/augmentation in Phase 3. |
| R4 | At least one DL model built with a modern framework (§6–7); explain architecture, I/O, loss, optimizer, LR, batch, epochs | Yes | YOLO26 (PyTorch/Ultralytics), documented in NB02/NB03. |
| R5 | Pretrained models allowed but **not** load → infer → show (§8); explain pretraining, transfer strategy, limitations | Yes | BASE-001 is only the baseline. Phase 3 fine-tunes on this domain. |
| R6 | Structured experiments: a baseline + **≥2 scenarios** with clear variables (§9–10) | Yes | BASE-001 + training experiments (E1 freeze vs full fine-tune, E2 augmentation, E3 input size) + occupancy-logic experiments. |
| R7 | Task-appropriate metrics (§11) | Yes | Detection P/R/mAP. Occupancy acc/P/R/F1/specificity/FPR + confusion matrix. Temporal metrics where the data allows. |
| R8 | Training analysis: train/val loss and metric curves; over/underfitting, stability, sensitivity (§12) | Yes | Phase 3 curves from fine-tuning runs. |
| R9 | Systematic model comparison incl. training time and parameters (§13) | If >1 approach | Yes: n vs s vs fine-tuned, cost vs accuracy. |
| R10 | Error analysis looking for patterns (§14) | Yes | Started in BASE-001 (scale, adjacent overlap, standing/walking). |
| R11 | Real-world suitability: performance, robustness, compute cost, scalability, limitations (§15) | Yes | Timing logged from BASE-001 onward. |
| R12 | Working application: input → inference with the *trained* model → output shown to user. Mockups don't count (§16) | Yes | Phase 10 (lightweight web/dashboard app). |
| R13 | User testing or an approved alternative practical evaluation (§17) | Recommended; alternative needs lecturer approval | **Open item**: decide between real user testing (e.g. café staff) or an alternative, and get approval. |
| R14 | Technical report with the prescribed 10-section structure (§18) | Yes | Phase 11. |
| R15 | AI Usage Log + integrity: no fabricated results, data or feedback (§19–22) | Yes | `docs/AI_USAGE_LOG.md`, `verified` flags on all AI-drafted labels. |

Deliverables (§23): (1) working DL application/system, (2) technical report. The notebooks, model and evidence support both.
Rubric: Data & workflow 20, Model construction 20, Behaviour/performance analysis 20, Real-world suitability 15, Application 15, AI use 10.

## 2. Scope
In scope: a single fixed CCTV view; per-seat occupancy from person detection, seat geometry and temporal logic; detector fine-tuning; evaluation; a demo app.
Out of scope: identity tracking and re-identification, multi-camera fusion, counting arbitrary objects, claims about other venues.

## 3. Research questions
- **RQ1 (detector):** How well does a COCO-pretrained YOLO26n detect people in this elevated, occluded, watermarked restaurant view, and does domain fine-tuning improve recall on held-out frames, especially for small and occluded people?
- **RQ2 (spatial association):** Which seat–box features (hip point, IoB, IoS, neighbour exclusivity) separate *seated* from *standing, walking or adjacent* people better than plain overlap?
- **RQ3 (temporal):** Does temporal state management (evidence accumulation, hysteresis, occlusion hold) reduce flicker and false occupancy without hurting recall? Which parts can this dataset actually test?
- **RQ4 (suitability):** Is the resulting system accurate and cheap enough for real deployment, and where does it break?

## 4. Architecture (simplest viable)
`Video → frames (PTS clock) → YOLO person detection → seat–box features → per-frame seat evidence → seat-centric state machine (EMPTY/OCCUPIED/OCCLUDED/UNKNOWN) → CSV + visualisation → evaluation`.
Tracking is **not** in the default pipeline (Finding 1). It is added only if an experiment shows a benefit.

## 5. Experiment plan
| ID | Kind | Variable | Status |
|---|---|---|---|
| BASE-001 | pretrained inference | YOLO26n@640 defaults | Done (preliminary GT) |
| TRN-E1 | training | transfer strategy: frozen backbone vs full fine-tune | Planned |
| TRN-E2 | training | data augmentation off vs on | Planned |
| TRN-E3 | training | input size 640 vs 960/1280 (small people) | Planned |
| CFG-E4 | inference config | NMS IoU / NMS-free head (Finding 3) | Planned (post-processing, *not* training) |
| OCC-E5 | occupancy logic | naive overlap vs seat-centric features | Planned |
| OCC-E6 | occupancy logic | no temporal logic vs hysteresis/occlusion-hold | Planned |

## 6. Evaluation methodology
Ground truth is independent of all models (human-verified labels). Splits: temporal on the unique timeline with 15-frame gaps, replay-aware (NB01). Parameters are tuned on **val** only, and **test** is touched once per final configuration. Metrics per seat, per scenario (behaviour tag), per state, and overall.

## 7. Risks and limitations (known now)
1. **One 17 s clip, one scene, with no real arrivals or departures.** Temporal transition metrics (confirmation and departure delay) cannot be measured on real events. Mitigation: obtain extra footage (preferred), or simulation that is clearly labelled as such (e.g. injected detection dropout).
2. Scene-level leakage: the same people appear in all splits, so the test set measures temporal, not cross-scene, generalisation.
3. Licensing: Shutterstock watermarked preview, captured from a browser. Internal academic use only.
4. Labels currently AI-drafted, so all metrics stay *preliminary* until a human verifies them.
5. Detector training data is small and correlated, which risks overfitting. This is monitored with the val curves.
6. CPU-only environment (2 threads): training experiments must be small (nano/small models, few hundred images).
