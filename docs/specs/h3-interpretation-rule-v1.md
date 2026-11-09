# Item 13 (H3 per area): interpretation rule for the movement-window rate gap

Recorded 2026-11-08 22:34:49 EST, while the item 13 run (commit aff5e7d, started before this note) was still running and before any item 13 result existed. Written outside the repo so the run's rows stay clean; committed with the H1-CV spec after the run ends. Its file timestamp and the run log's end time show the order.

"Movement-window rates differ after thinning (draw 0: KS 0.44, M1 ≈ 2× PMd), favoring M1. If H3 is supported under the thinned rule, the claim is 'consistent with more velocity information per M1 unit, confounded by movement-period firing rate'. If not supported, the null holds despite a bias toward M1."

Source of the draw-0 figure: the --quick smoke run of experiments/per_area.py (movement-window KS after thinning 0.441; median movement-window rate M1 3.49 Hz, PMd 1.52 Hz). A rate property of the unit data, independent of any decoder.
