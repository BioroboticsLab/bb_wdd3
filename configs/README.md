# Configuration

Everything is driven by [`config.yaml`](config.yaml). Training, evaluation and the viewer all read
the same file, which is why changing a post-processing value in the dashboard changes what
`ckpt_eval.py` will report afterwards.

`train.sh` copies the config into `ckpt/<run_name>/config.yaml` when a run starts. That snapshot is
the only record of how a checkpoint was produced — the live file will have moved on.

## `post_process` — the parameters that decide dance-level results

These control how per-window detections are clustered into waggle runs. Dance-level metrics are
sensitive to them, and they are **tuned values, not defaults** — a search produced them. Treat a
change here as an experiment, not a tweak.

| Key | Current | Meaning |
|---|---|---|
| `spatial_threshold` | 49.4 | DBSCAN radius in pixels, expressed at a reference width of 1000 px and rescaled per video. **Ignored when `cluster_radius_mm` is set**, except as the fallback for videos of unknown scale |
| `temporal_threshold_ms` | 130.3 | How far apart in time two detections can be and still belong to the same run. In milliseconds, so frame rate does not matter. Measured between the midpoints of the detections; ignored when `max_pause_ms` is set |
| `max_pause_ms` | not set | Replaces `temporal_threshold_ms`: the largest pause between the end of one detection and the start of the other. `0` = they must overlap or touch — see below |
| `confidence_threshold` | 0.2175 | Detections below this are dropped before clustering |
| `min_samples` | 2 | DBSCAN `min_samples` |
| `direction_threshold_deg` | 45 | Angular separation beyond which detections will not cluster together. **`0` disables the direction dimension entirely** |
| `cluster_radius_mm` | 5.3 | Clustering radius in millimetres on the comb — see below. `null` restores the plain `spatial_threshold` behaviour |
| `mode` | `mean` | How a cluster is summarised into one prediction: `mean` or `median` |
| `strategy` | `cluster_consolidate` | Window-level strategy. Also accepts `nms`, `max`, `weighted`, `cluster_max`, `line_nms`; only `cluster_consolidate` is used in practice |
| `temporal_threshold` | 8 | Legacy frame-based threshold, used only by the window-level path. `temporal_threshold_ms` is the one that matters |

### `cluster_radius_mm`

One value for all sources: "this many millimetres apart on the comb still counts as the same dance".
Pixels are converted with the scale of the recording (`px_per_mm` in `src/utils/dance_eval.py`),
because the camera distance differs between recordings, also within one lab. The scale comes from
the comb cells seen in the recording (5.3 mm from centre to centre) and is stored in
`src/data/combcell_annotator/output/cell_px.csv`. A recording that is not in the file gets the median
of its setup (the lab, for Nieh setup and day, e.g. T4-D1).

For a new recording, measure the scale; nothing has to be tuned:

```bash
python src/data/combcell_annotator/measure_cells.py path/to/video.mp4
```

Configs with the former `bee_size_multiplier` still load: 1 bee length = 2 cells = 10.6 mm.

### `max_pause_ms`

The midpoints of a long and a short detection of the same run can be far apart although the two
overlap. With `max_pause_ms` the clustering compares the end of one detection with the start of the
other. Two detections are neighbours if

`(distance / cluster_radius_mm)² + (pause / max_pause_ms)² + (angle / direction_threshold_deg)² <= 1`

(the angle is compared as the distance between unit vectors). The pause is 0 if they overlap.

- **Full frames** use `max_pause_ms: 0`. The windows start every few frames, so the detections of one
  run overlap. A longer pause joins the run with the turn after it.
- **Crops** (`post_process`) keep `temporal_threshold_ms`.

### `post_process_fullframe` and `post_process_fullvideo`

Clustering for full-frame predictions: `post_process_fullframe` for the view `fullframe` (windows with a
labelled run), `post_process_fullvideo` for the view `labelled_span` (first to last labelled run) and for
whole videos in the viewer. Without these blocks `post_process` is used. Settings tuned only on the windows
with a labelled run can join a run with the turn after it, and the score of `fullframe` does not show it.

### Restoring the baseline

[`post_process_baseline_tim.json`](post_process_baseline_tim.json) holds a known-good tuned
parameter set, captured before later searches overwrote the live config. The dashboard's optimiser
writes its best result straight into `config.yaml` (backing the old one up to
`config.yaml.bak.<timestamp>`), so this file is what you compare against when a search makes things
worse.

## `eval` — two levels

How the score is computed is described in the [main README](../README.md#evaluation).

| Key | Meaning |
|---|---|
| `batch_size` | Evaluation batch size |
| `confidence_threshold` | Decode threshold, deliberately near zero so metrics see the full precision/recall curve |
| `max_dets` | Top-N detections kept per window, ranked by confidence — the equivalent of COCO's `maxDets`. **Feeds the dance-level pipeline too**, so changing it moves dance-level numbers |
| `metric` | Which validation metric selects `best.pth` |
| `fullframe` | Full-frame inference, `{long_side: 640, stride: 4}` if not set: size of the longer side in pixels (never enlarged, `0` = original) and frames between two windows. The post-processing is tuned for these values |
| `map_freq` | Compute mAP every N epochs during training. The full sweep is expensive, so this is not 1 |

`window_level` scores individual 16-frame windows; `pos_thresholds` are in pixels. `dance_level`
scores complete waggle runs after clustering; its `pos_thresholds_mm` are in millimetres on the comb.
Each block has an `enabled` flag — window-level is currently off, dance-level on.

Both take `iou_thresholds` as a `[min, max]` range (temporal IoU, stepped internally) and
`angular_thresholds` as a list of degrees. A prediction matches a ground-truth dance only if it
passes position, temporal IoU **and** angle simultaneously.

> `pos_thresholds_mm` 10.6, 21.2 and 31.8 are one, two and three bee lengths. Until 2026-12-29 the
> limits were fractions of the frame (`pos_thresholds` 0.045, 0.09, 0.135), which allowed about 3.5 mm at
> the closest camera and 25 mm at the farthest one, and more sideways than up and down. Scores from
> before that date are not comparable. Configs that still have `pos_thresholds` are scored with the
> three limits above.

## `model`

| Key | Meaning |
|---|---|
| `pretrained` | Load Kinetics-400 weights into the R(2+1)D-18 backbone |
| `self_attention` / `cross_attention` | Head architecture. Both `false` gives 3D-conv heads; `self_attention` gives per-head temporal transformers; `cross_attention` has the temporal head attend to spatial features. **Setting both raises `ValueError`** |
| `transformer_heads`, `transformer_layers` | Only used when an attention mode is on |
| `dropout` | Dropout in the heads |
| `grid_size` | Detection grid, 28×28 over the 224×224 input |
| `max_detections_per_cell` | Detections per grid cell |
| `n_classes` | 1 — waggle or not |

## `loss`

Multi-task weights: `lambda_obj`, `lambda_coord`, `lambda_direction`, `lambda_temporal` and
`lambda_noobj`. The last is far smaller than the rest because the grid is overwhelmingly empty and
an unweighted no-object term drowns out everything else.

`use_varifocal` switches the objectness term to varifocal loss (with `varifocal_gamma`), intended to
address overconfident predictions. `quality_decay` controls how target quality falls off with
distance from the true position.

## `data` and `augmentations`

`label_edits` is the file with the label edits of the viewer (default `data/annotations/gt_overrides.json`).
The evaluation needs it.

`window_size` (16) frames per sample at `width`×`height` (224). `train_ratio` splits per base
recording, never per file, so the same footage at two resolutions cannot straddle the split.

`data_fraction_divisor` subsamples the **training** set only — 1 uses everything, 4 uses a quarter.
Handy for fast iteration, easy to leave set by accident.

Augmentation probabilities are all `prob_*` keys with an accompanying range. `mean` and `std` are
computed from the training set; the three channels are identical because the pipeline converts to
greyscale and repeats the channel.

## `train`, `system`, `logging`

Standard: `batch_size`, `epochs`, `lr`, `weight_decay`, `warmup_ratio`, `betas`, `use_amp`,
`ema_decay`, `val_freq`, `num_workers`, `seed`, `device`. Evaluation always uses the EMA weights.
`wandb_project` names the Weights & Biases project.

## Unused keys

Present in the file but read by nothing. Left in place rather than removed, but do not expect
changing them to do anything:

- `logging.checkpoint_dir` — checkpoints go to `ckpt/<run_name>/`, set by `train.sh`
- `data.subset_size`
