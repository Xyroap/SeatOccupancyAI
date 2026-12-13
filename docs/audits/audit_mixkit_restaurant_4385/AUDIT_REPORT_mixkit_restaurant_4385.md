# Audit: mixkit_restaurant_4385 (code run by Claude, measured)
| Property | Value | Method |
|---|---|---|
| Size / frames | 1280x720, 359 decoded = nb_frames 359 | ffprobe + OpenCV decode |
| Timing | CFR 24 fps, interval ratio 1.00002, not VFR | ffprobe PTS |
| Duplicates/loops | none (nearest non-adjacent frame distance min 2.26, never <1; top spike f209 is motion, not a replay) | downscaled gray NN match |
| Camera | static: median 0.03 px/frame, region shifts vs f0 <=1 px (left wall 2.9 px at end) | ORB affine + per-region ORB |
| Time-lapse | TRUE (observed): parties arrive/eat/leave within 15 s, ghosting. Factor not measurable (assumed >=~100x, unverified) | visual + Mixkit tag |
| Overlays | none seen | visual |
## Seats
8 seats (R01-R09 minus R10 dropped: banquette end is underexposed/at frame edge, unreadable) + 2 controls. R01-R05 left bistro chairs, R06-R09 banquette. Polygons are DRAFT, drawn on f0 and checked on f0/179/358 and contact sheets; banquette polygons were moved once after the first overlay missed hip positions.
Hard cases: heads of R02/R07 occupants overlap R01/R06 polygons (adjacent_overlap); a large pendant lamp hides the lower-left; table hides hips; heavy motion blur at f212-240.
## Events (events csv): real transitions
sit_down: R03, R07 (~f75-90), R04, R05 (~f212-236), R08, R09 (low conf). leave: R03, R07 (~f60-75), R02 (~f144-156), R06 (low). Total 10 transitions, most medium/low confidence. No seat has a long stable empty->occupied sequence in real time.
## Suitability
detector_training: yes (crowded seated people, new viewpoint). single_frame_occupancy_eval: yes, after human verification (seats R03-R09). temporal_eval: NO for delay in seconds (time-lapse, speed unknown); only usable for "is a sit_down detected at all" and flicker sanity. hard_negative_examples: yes (waiter, standing men, coats on bench, head overlap). application_demo: limited.
## Limitations / human must verify
All labels/polygons/events are DRAFT (verified=False). Transition frames are window midpoints. R06/R08/R09 events low confidence. Speed factor unknown. Licence page must be re-read.
## Code
work/audit_tech.py, work/make_restaurant.py (copied into scripts/). Loader fix: seatocc.annotation.load_annotations now keeps "NA".
