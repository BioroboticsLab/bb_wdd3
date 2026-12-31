# Scripts

Diagnostics and one-off analyses. These are working tools rather than a maintained CLI — several
carry hardcoded paths or video names, noted below. Run them from the repository root.

Scores are computed in one place only, `src/eval/evaluation.py` (see the [main README](../README.md#evaluation)).
A script that needs one calls it.

## `build_candidates_fullvideo.py`

Lists predicted runs with no labelled run nearby, most confident first, from the predictions that
`src.eval.ckpt_eval --save` writes. Input for a label review.

## `realtime_pipeline.py`

Measures how fast full-frame inference runs, in plain PyTorch and with TensorRT.

## `analyze_balance.py`

Waggle-run distribution across the train/val split, broken down by recording site. Useful for
checking that a split has not accidentally concentrated one lab on one side.

> **Hardcoded to horus.** Three absolute paths point at
> `/home/landgraf/workspaces/waggle_net/bb_wdd3`. Edit them, or run it there.

The site names differ from the filename prefixes used elsewhere in the codebase:

| Prefix | Codebase name | This script |
|---|---|---|
| digit | berlin | Berlin |
| `T` | nieh | San Diego |
| `C` | sharoni | Jerusalem |

## `propagate_gt.py`

Copies ground-truth overrides made on a 60 fps recording down to its 30 fps and 15 fps variants,
scaling frame numbers by the rate ratio. Saves correcting the same annotation three times.

> **Hardcoded to one recording** — the `C1_11_03_25…` sharoni clip, in `BASE` at the top of the
> file. Change it for anything else.

## `test_det.py`

Nine lines: runs the train/val split five times and prints the counts, to confirm it is
deterministic under a fixed seed. Not a test in the `pytest` sense — the actual test suite is in
`tests/` and `src/tests/`.
