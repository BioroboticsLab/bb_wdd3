# Nieh annotation review, 2026-12-07

Record of what was checked by eye in the Nieh videos, what was found, and which runs are left out of training. Written so Tim and the paper methods can cite it.

## Summary

- 233 of 18692 Nieh waggle runs (1.2%) are to be left out of training: 2354 of 192944 windows (1.2%), in 51 recordings (11 of them lose every run). Counted on one 960x540 native-fps copy per name; other resolution and fps copies follow the same runs.
- Left out, not corrected: there was no time to correct runs, and no script applies viewer corrections to the training CSV.
- Left out without replacement: the exclusion list is applied after the split, balance and cap step (`main.py`, `drop_excluded`), so nothing takes the place of the removed windows. The test set is not changed.
- Most of the loss is T8 day 1 (see the table). Only part of the data was reviewed (see Coverage); the rest is unaudited.

## Coverage

Reviewed by one person, by eye, in Tim's viewer, with one 960x540 native-fps copy per name (names without that copy fall back to the nearest copy, e.g. `T1-D1-B1-V1-C` is shown at 480x270). The viewer lists recordings alphabetically.

- About 300 recordings in list order: all of T1 (172), all of T10 (103), all of T11 (15) and the start of T12 (up to `T12-D1-B84-V5-E`).
- T8 day 1 from `T8-D1-B50-V1-E` to `T8-D1-B60-V2-E` (67 recordings, 1121 runs).
- A few single recordings: `T8-D3-B53-V11-C`, `T8-D3-B55-V11-C`, `T8-D3-B56-V11-C`, `T9-D1-B62-V4-C` (fine), `T9-D1-B65-V14-C`, `T9-D2-B69-V8-E`, `T9-D3-B69-V9-E`, `T6-D1-B36-V8-C`, `T6-D1-B40-V7-C`.
- Not reviewed: T2 to T5, nearly all of T6 and T9, T8 days 2 and 3 and the rest of day 1, the rest of T12, T13, T14. There is no T7 in the data.
- Rule used: a recording or run that was passed without a note is taken as fine. The review was by eye and does not rule out small position errors or missed waggles.

## What was found

| Issue | Meaning |
|---|---|
| camera | the camera moves, so the position of the run is not usable (the model assumes a static camera) |
| no_waggle | no waggle at the annotation, e.g. the bee only turns |
| cut_off | the bee is at the image border and only partly visible |
| position, timing | a waggle may happen, but not where or when annotated |

Observations:

- Camera movement is mostly in the first run of a recording (e.g. frames 29-44, 64-89, 66-103), as if the camera is still being positioned.
- Position and timing errors are concentrated in T8 day 1: nearly every name of the `B50` session (`V2` to `V12`), also `B52`, `B53`, `B55`, `B59`. In the reviewed part of T8 day 1, 14% of the runs are left out; in T1, T10 and T11 about 1%.
- The same video can have good positions under one name and bad ones under another: `T1-D3-B8-V4-E` (R1-R3 wrong) shares its video with `T1-D3-B5-V2-E`, which looked fine. So the error is in how a name was annotated, not in the video or a coordinate transform.
- Missed waggles: `T9-D3-B69-V9-E` has two correct annotations, but other waggle runs there are not annotated. This lowers measured precision.

## Runs left out

| Recording | Runs left out | Runs in recording | Issue | Note (from the review) |
|---|---|---|---|---|
| `T1-D1-B3-V5-C` | all 8 runs | 8 | position | waggles there but not at the right location, timing right; maybe the bug Tim fixed |
| `T1-D1-B9-V2-C` | R1 | 11 | camera | camera moving |
| `T1-D2-B4-V5-E` | R1 | 2 | camera | camera moving |
| `T1-D2-B5-V1-E` | R1 | 5 | camera | camera moving |
| `T1-D2-B5-V4-E` | R1 | 3 | no_waggle | not a run, no waggle |
| `T1-D2-B5-V4-E` | R2 | 3 | camera | moving camera |
| `T1-D2-B6-V1-E` | R1 | 11 | no_waggle | not a run |
| `T1-D2-B6-V8-E` | R1 | 6 | camera | moving camera |
| `T1-D3-B2-V8-E` | R1 | 7 | cut_off | dance hardly visible at the border of the recording |
| `T1-D3-B3-V1-E` | R1 | 3 | camera | a lot of camera movement, no waggle at the annotation |
| `T1-D3-B3-V5-E` | R1 | 10 | camera | a lot of camera movement |
| `T1-D3-B6-V8-E` | R1 | 15 | camera | a lot of camera motion, maybe exclude |
| `T1-D3-B6-V9-E` | R1 | 18 | camera | a lot of camera motion (user wrote T1-D3-B6-V9) |
| `T1-D3-B8-V4-E` | R1 | 22 | position | position weird; same problem Tim fixed? |
| `T1-D3-B8-V4-E` | R2 | 22 | position | strange |
| `T1-D3-B8-V4-E` | R3 | 22 | position | same problem |
| `T1-D3-B8-V7-E` | R1 | 6 | cut_off | at the border, only the head visible; maybe exclude |
| `T1-D3-B8-V8-E` | R2 | 12 | camera | camera moves, position drifts too much; remove |
| `T1-D3-B9-V6-E` | R1 | 14 | no_waggle | I do not think that is a run |
| `T6-D1-B40-V7-C` | R15-R35 | 35 | position, timing | R15-R35 bad position and timing |
| `T8-D1-B50-V10-E` | all 4 runs | 4 | camera, position | run 1 not a waggle and camera moving; the positions are not right, the waggle happens somewhere else |
| `T8-D1-B50-V12-E` | all 8 runs | 8 | position | waggle happens but the coordinates are not correct |
| `T8-D1-B50-V2-E` | R4-R7 | 7 | position, timing | R4-R7 bad position and timing |
| `T8-D1-B50-V3-E` | all 21 runs | 21 | position | same position issue, timing hard to tell |
| `T8-D1-B50-V4-E` | R2-R19 | 19 | position, timing | only R1 usable, the others have wrong position and timing |
| `T8-D1-B50-V5-E` | R1-R16 | 19 | position, timing | R1-R16 position/timing issue |
| `T8-D1-B50-V6-E` | R1-R14 | 23 | position, timing | R1-R14 position/timing issue (maybe only position) |
| `T8-D1-B50-V9-E` | all 6 runs | 6 | position | position not right |
| `T8-D1-B51-V1-E` | R1 | 5 | camera | too much camera motion |
| `T8-D1-B51-V6-E` | R1 | 13 | camera | too much camera motion |
| `T8-D1-B52-V2-E` | R13-R17 | 17 | position, timing | bad position and timing |
| `T8-D1-B52-V3-E` | all 5 runs | 5 | camera, position | R1 too much camera motion, all positions bad |
| `T8-D1-B52-V4-E` | all 6 runs | 6 | position | positions are bad (name written without -E in the notes) |
| `T8-D1-B53-V3-E` | R5-R31 | 31 | position, camera | position likely wrong and camera drift from R5 on |
| `T8-D1-B53-V5-E` | R3 | 59 | camera | too much camera motion |
| `T8-D1-B55-V2-E` | all 11 runs | 11 | position | all runs bad position |
| `T8-D1-B56-V5-E` | R1 | 15 | camera | waggle, but the camera drifts a lot |
| `T8-D1-B57-V1-E` | R1-R2 | 27 | camera | a lot of camera drift |
| `T8-D1-B57-V5-E` | R1-R2 | 46 | camera, no waggle | R1 a lot of camera drift, R2 not a waggle |
| `T8-D1-B57-V8-E` | R1 | 17 | camera | a lot of camera motion |
| `T8-D1-B57-V9-E` | R1 | 6 | camera | a lot of camera motion |
| `T8-D1-B58-V3-E` | R1 | 7 | position, no waggle | position and/or timing error, does not look like a dance |
| `T8-D1-B59-V1-E` | all 1 runs | 1 | camera | bad position due to camera motion, only one run |
| `T8-D1-B59-V9-E` | all 2 runs | 2 | position | bad position |
| `T8-D3-B56-V11-C` | R1-R2 | 7 | cut_off | occluded by the image border |
| `T9-D1-B65-V14-C` | all 16 runs | 16 | position, timing | all positions wrong, probably timing too |
| `T10-D1-B76-V4-C` | R1 | 8 | no_waggle | only a tilt of the body while the bee turns |
| `T10-D1-B76-V5-C` | R1 | 11 | no_waggle | not a waggle either |
| `T10-D1-B80-V3-C` | R1 | 16 | cut_off | too occluded, only part of the bee visible at the edge |
| `T10-D1-B80-V4-C` | R1 | 7 | no_waggle | not a waggle |
| `T10-D1-B81-V3-C` | R1 | 10 | no_waggle | bee just turning a little |
| `T10-D2-B80-V1-E` | R1 | 6 | no_waggle | not a waggle |
| `T10-D2-B80-V1-E` | R2 | 6 | no_waggle | not a waggle |
| `T11-D2-B82-V3-C` | R2 | 13 | no_waggle | not a waggle run |
| `T12-D1-B83-V4-E` | R2 | 19 | camera | camera moves a lot, drifts, not tracking the bee |

Left out, per experiment: T1 26 of 1710, T6 21 of 3375, T8 161 of 3453, T9 16 of 1948, T10 7 of 1042, T11 1 of 249, T12 1 of 1074 runs.

## Flagged but kept

- `T1-D2-B6-V5-E` R10 (too_long): much longer than the waggle; maybe leave, other runs likely the same.
- `T1-D2-B7-V1-E` R1 (camera): camera moves but tracks the bee well; maybe include.
- `T9-D1-B62-V4-C` looked fine.

## Decisions

- Left out for training only. The test set keeps these runs, so remaining camera-moving and non-waggle runs count against the model there. Open: also remove them from the evaluation.
- Entries with unclear wording: `T8-D1-B50-V2-E` (R1 kept, the note "too much camera motion" was withdrawn), `T8-D1-B50-V4-E` (only R1 kept).
- The exclusion list is `configs/excluded_runs_review.csv` (same format as `configs/excluded_runs.csv`); status: see the commit history, not yet used by a config at the time of writing.

## Open questions for Tim

1. Which position bug did he fix earlier, and could names such as `T1-D1-B3-V5-C`, `T1-D3-B8-V4-E` and the T8 day 1 names have missed that fix?
2. How were the Nieh names made, and why do names of one video differ in position?
3. Were all waggle runs meant to be annotated, or only some?
4. Should flagged runs leave the test set as well?

## Source

The first part of the list is `configs/review_flags.csv` (30 entries). The T8 day 1, T9 and T6 part was given as run lists in the same session. The run lists above were generated from the annotation table.
