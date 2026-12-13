# Audit: mixkit_office_914 (code run by Claude, measured) - PARTIAL
| Property | Value | Method |
|---|---|---|
| Size / frames | 1280x720, 495 decoded = nb_frames 495 | ffprobe + decode |
| Timing | CFR 23.976 fps, ratio 1.00002, not VFR | PTS |
| Duplicates/loops | none (NN distance min 4.09) | frame match |
| Camera | **MOVING**: slow lateral drift with parallax. f494 vs f0: far wall 30 px, mid tables 46 px, near desk 81 px (global affine says only 17 px and is misleading) | per-region ORB |
| Time-lapse | uncertain: discontinuity at f243-245 (people jump from absent to near-camera to far), Mixkit tag says time lapse | visual + diff spikes |
## Not produced (deliberately)
seat_map, events, draft labels and GT are NOT produced yet. Because of the parallax, polygons must be drawn at keyframes (f0, f494) and interpolated per depth; the loader needs a `poly_end` extension. Gemini's lead (O04 leaves in first second) is unchecked. Candidate seats: bottom desk row (chairs ~x400-520, 650-760, 1000-1100 at y 560-700 on f0) and mid-row chairs; one chair (reindeer cover) is occupied at f0 and empty by f236.
## Suitability (provisional)
detector_training: yes. single_frame eval: only with keyframed polygons. temporal_eval: no. hard_negative: yes. demo: no.
