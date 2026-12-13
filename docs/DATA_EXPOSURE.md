# Data exposure register (what each labelled frame set has already been used for)

Written before Phase 7 of the final project. "Exposed" = results on it were looked at and reported, even when the decision was not based on it.

| Data | Frames | Labels | Used for | Status for a final evaluation |
|---|---|---|---|---|
| Pilot `test_image_3.mp4`, GT frames 59-359 (train) | 21 | AI-draft seat labels | BASE-001; pseudo-label fine-tuning images (TRN-E1/E2 train); OCC-E5 development; posture threshold (OCC-E8c) | DEVELOPMENT |
| Pilot GT frames 389-434 (val) | 4 | same | TRN val; OCC-E5; OCC-E8c check | DEVELOPMENT |
| Pilot GT frames 464-554 (test) | 7 | same | Reported in TRN-E1 (nb04) and OCC-E5 (nb05); never used to choose a parameter | EXPOSED (looked at, not used to decide) |
| Restaurant `mixkit_restaurant_4385`, 54 GT frames | 54 | AI-draft seat labels + draft table zones | BASE-002, TRN-E1/E2, OCC-E5/E6/E7 evaluation; zone redesign by the student after looking at it; passers-by checks; TRN-E2 diagnostics | EXPOSED, heavily |
| Office `mixkit_office_914` | all | none | detector-only unlabeled frames | no labels: cannot be evaluated |
| Student's own recordings (protocol A-dev/A-test/B-test) | – | – | not yet recorded | would be the only truly sealed test |

Consequences stated up front:
1. No labelled frame set is sealed. Any number produced in Phase 7 is **preliminary / non-confirmatory** and is reported as such.
2. Labels are AI-assisted drafts, not human-verified. Zones were drawn by an AI draft and corrected once by the student.
3. Decisions are limited to what is declared in `docs/PHASE7_PROTOCOL.md` and made on the DEVELOPMENT rows only.
