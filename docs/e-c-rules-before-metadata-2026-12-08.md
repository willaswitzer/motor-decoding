# E-C rules fixed BEFORE reading monkey C's metadata table (2026-12-08)

Known at this point: C's 53 CO file names and dates (DANDI listing), file sizes, and item 15's
2013-10-03 record (159 rewarded trials, 71 units, 68 after the 0.5 Hz filter, M1 only). Nothing else
about C's later sessions.

1. Day 0: the earliest C CO session meeting item 15's day rule (>= 150 rewarded trials, >= 50 units
   after the 0.5 Hz filter on its training block) and the field rule (5). Item 15 already applied
   this rule on 2026-11-09: 2013-10-03.
2. Later-session exclusions (dates and counts only):
   a. missing an entire array day 0 records (E v2 rule, unchanged);
   b. fewer than 100 rewarded trials (test block >= 15 trials, n_cal >= 7, enough for the
      6-target feasibility minimum; excludes none of M's sessions, min 174);
   c. missing go_cue_time, target_id or cursor_vel (field rule).
   Arrays present on day d but not on day 0: unused, like channels active only on day d.
3. Windows: a window keeps M's bounds if it holds >= 3 included C sessions; otherwise it is the
   window of the same width (inclusive days) starting at the first included C session on or after
   M's start. Early [14, 32] (width 19); late [462, 508] (width 47).
4. Minimum per window: if, after (2) and (3), a window holds fewer than 3 included sessions, H4 and H5
   are "inconclusive (too few sessions)".
5. Groups for the descriptive slope bootstrap: early, middle (between the windows), late, beyond
   (after the late window).
