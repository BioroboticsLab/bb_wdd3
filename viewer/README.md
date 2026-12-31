# Waggle Dance Viewer

Browser dashboard for the WaggleNet pipeline. It started as a ground-truth inspector and has grown
into the main tool for working with the model: it overlays predictions on video, lets you edit
annotations, exposes each stage of the data pipeline, and runs the full evaluation with
post-processing parameters you can change and immediately re-score.

## Starting it

```bash
./restart_server.sh
```

The wrapper kills any dangling instance, then starts the server with a checkpoint loaded. Note that
it binds `0.0.0.0`, not localhost — see [Remote access](#remote-access). To run the server directly:

```bash
.venv/bin/python viewer/server.py \
    --checkpoint ckpt/clean_split_v1/best.pth \
    --device cuda:0
```

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `localhost` | Bind address. `0.0.0.0` exposes it on the network |
| `--port` | `5050` | |
| `--checkpoint` | none | Model `.pth`. **Without it the prediction and evaluation features are disabled** and the server is a ground-truth viewer only |
| `--device` | auto | `cuda:0`, `cpu`, … Auto picks a GPU if one is available |
| `--external-videos` | none | Directory of unannotated video to run inference over |
| `--config` | `configs/config.yaml` | Config of the checkpoint's run. Needed when the model options or post-processing differ from `configs/config.yaml` |
| `--jpeg-quality` | `85` | Quality of the frames sent to the browser. Lower it for a slow connection |
| `--annotations` | `data.annotations` of the config | Load a different annotation CSV, e.g. a preview of a correction |
| `--lab` | all | Load only these labs: `berlin`, `jerusalem`, `ucsd`, `bristol` (several allowed) |
| `--filter` | all | Load only videos whose name contains this text, e.g. `berlin2024` or `ds15fps` |
| `--debug` | off | Flask debug mode |

`--lab` and `--filter` combine (both must match) and shorten startup. Videos keep the train/val
assignment they have in the full dataset. Evaluation and optimization then cover only the selected
videos. Note that saving optimized parameters still
writes to the shared `configs/config.yaml`.

Configuration is read from `configs/config.yaml` at the repository root, or from the file given with
`--config`:

- `data.split_file` and `data.same_video`: the saved train/validation split. Without `split_file` the
  split is drawn from `train_ratio`.
- `post_process`, `post_process_fullframe`, `post_process_fullvideo`: clustering of the crops, of the full
  frames on the Evaluate page and of whole videos (see [configs/README.md](../configs/README.md)). The time slider sets `max_pause_ms` if the config has it, else `temporal_threshold_ms`.
- `eval.peak_filter` and `eval.dance_level`: peak filter and matching thresholds, as in training.

## Remote access

The server binds `localhost` by default, so tunnel to it:

```bash
ssh -N -L 5050:localhost:5050 <host>
```

Then open <http://localhost:5050>. Binding `--host 0.0.0.0` and connecting directly also works where
the port is reachable, but exposes the dashboard — including its annotation-editing endpoints — to
anyone who can route to the machine.

> The startup banner prints a tunnel command naming `horus` regardless of where it is running. It is
> hardcoded; ignore it if you are on another machine.

## Main view

Pick a recording from the sidebar. Badges mark whether it is in the **T**raining set or the **V**alidation
set, and the number is its ground-truth run count. **–** marks recordings that are left out
of both (`drop_clip` in `configs/val_review_notes.csv`, e.g. the tunnel experiments). Type `:val`, `:train` or
`:excluded` in the search field to list only these. Recordings that exist at several resolution or
frame rate tiers show one tab per tier — the same footage re-encoded, useful for checking that
predictions are resolution-invariant.

The right panel has four tabs:

- **Annotations** — the ground-truth runs, with frame ranges. Click one to jump to it.
- **Predictions** — the predicted runs, to accept missing ones into the ground truth
  (see [Reviewing predictions](#reviewing-predictions)).
- **Inspector** — the data pipeline, stage by stage (see below).
- **Model** — what the network sees for a given bee.

## Predictions

Toggle with the **Predictions** button or `P`. The first dropdown selects what the model gets to see:

| Source | Shows |
|---|---|
| **Crops at annotations** | predictions on the 224 px crops around the annotated runs. The model is told where to look |
| **Whole video** | predictions on the whole frames of the whole video, without using the annotations. **Run Inference** computes them |

Whole-video inference is the full-frame inference of the evaluation: frames are shrunk to 640 px on the long
side and a window starts every 4 frames (`eval.fullframe` in the config).

Results are stored in `viewer/.pred_cache/` and survive a restart. A retrained checkpoint, a changed
config or, for crops, a changed annotation table is computed anew; old folders can be deleted.

The second dropdown selects what is drawn:

| Mode | Shows |
|---|---|
| **Raw (decoded)** | every per-window detection above threshold, straight out of the grid |
| **Averaged** | crops: detections merged across overlapping windows (the same as Raw if the config has `average_overlapping: false`). Whole video: the final runs |
| **Runs (clustered)** | full post-processing — DBSCAN in millimetres and seconds, producing one marker per waggle run |

**Runs (clustered)** is the mode that corresponds to what evaluation scores, so it is the honest one to
judge quality by. Raw and Averaged are diagnostic: they show how much of the model's output the
clustering is absorbing.

The confidence slider filters live without re-running inference. The device chip toggles inference
between GPU and CPU.

## Reviewing predictions

The **Predictions** tab lists the predicted runs above the confidence slider in the order of the video.
**Only missing ones** hides those already in the ground truth: runs that overlap an annotated run in
time and are at most 1.5 bee lengths away from it. **Only between first and last label** hides those
outside of the annotated part of the video. Choose **Whole video** as the source, otherwise the list only
covers the surroundings of annotated runs.

A prediction that is not accepted needs no mark: it counts as a false positive wherever the evaluation
scores the video.

Annotated and predicted runs are marked the same way: while a bee waggles, it has a yellow ring, an arrow
and a label, and the entry in the list has a yellow frame. Up to one second before and after that, only a
faint dot shows the place. The ring of a predicted run is dashed. The selected run always has its ring, which
is thin and white while the bee does not waggle.

Selecting a run zooms in on it. `Space` plays the run in a loop, `P` hides the markers, `Z` changes the
zoom. Then:

- `Enter` or ✓ adds the run to the ground truth and goes on to the next one.
- If the angle is wrong, drag on the video in the waggle direction: the arrow on the bee follows. `Enter`
  adds the corrected run and goes on, `Escape` drops the correction. This works during playback too.
- `E` or ✏️ opens the run in the editor, to correct position, direction or frames. For a run that is
  already in the ground truth, this edits the existing annotation.

Accepted runs are saved like other edits (see below), with a `source` field that names the checkpoint and
the confidence. Labels picked from a model's own predictions favour that model in an evaluation; the field
allows to leave them out.

On a trackpad, pinch to zoom in and out, up to 16×, and move the picture with two fingers. While your
fingers move, the picture that is already there follows, and what lies around it is darker. The sharp
picture is loaded when they rest. Double-clicking the video zooms in on any spot, or selects the predicted
run shown there. Selecting a run centres on it again, `Escape` goes back to following the annotated runs.
From 2× on, frames are cut from the widest copy of the recording, so the picture is as sharp as the footage
allows whichever copy is open.

## Editing ground truth

`N` starts a new run, `Delete` removes the selected one, `Enter` saves, `Escape` cancels. The run being
edited, or selected in the list, has an arrow on the video. Dragging anywhere turns it, dragging its dot
moves it. For a new run, drag from the bee in the waggle direction. Edits are **not** written
back to the annotation CSV — they go to a sidecar `data/annotations/gt_overrides.json` recording
additions, modifications and deletions separately, so the original stays intact and any edit can be
reverted. See [`gt_overrides.py`](gt_overrides.py).

`scripts/propagate_gt.py` copies overrides made on a 60 fps recording down to its 30 and 15 fps
variants, so the same correction does not have to be made three times.

## Inspector

Press `I`. Walks one annotation window through the pipeline exactly as training sees it:

`raw` → `crop` → `transform` → `sample` → `target` → `output`

It delegates to the dataset's own debug path rather than reimplementing anything, so what it shows
is what training actually produces. Useful when a model is training badly and you suspect the
inputs. Crop mode can be switched between centred (inference) and random-offset (training), and the
augmentation pipeline can be applied or bypassed.

## Model view

Press `M`. Given a frame and a bee position, shows the crop the network receives, optionally
augmented — the answer to "is the bee even inside the crop?"

## Evaluation dashboard

The **Evaluate** button, or <http://localhost:5050/eval>.

The page shows the score of [`src/eval/evaluation.py`](../src/eval/evaluation.py), the same as training and
`src.eval.ckpt_eval`. The [main README](../README.md#evaluation) describes which recordings, labels and runs count,
and the three views to choose from: crops, full frame at the labelled runs, full frame from the first to the last
label.

**Run Evaluation** predicts the videos that have no stored predictions yet. The predictions are kept in
`viewer/.pred_cache/`, the same as in the main view. The score is computed again whenever a label is edited.

**Re-clustering**: the post-processing parameters have sliders, and changing one scores the stored predictions
again without running the model.

**Optimize** searches for better parameters (Optuna) for the chosen view and metric, dance mAP by default. The
best ones found can be written to the block of that view in the config; the previous file is kept as
`<config>.bak.<timestamp>`. The search and its result use the same recordings, so the gain is too optimistic.
`src.eval.tune` checks on recordings that were not used for the search.

Clicking a video in the results table opens a per-video breakdown of matched and missed dances.

## External videos

With `--external-videos <dir>`, the sidebar gains an **External Videos** section for footage that has
no annotations. **Run Inference** processes a whole video and shows the predictions; there is
nothing to score against, but it is the way to see how the model behaves on new material.

## Keyboard shortcuts

| Key | Action |
|---|---|
| `Space` | Play / pause |
| `←` / `→` | Previous / next frame |
| `Shift+←` / `Shift+→` | Jump 10 frames |
| `1`–`9` | Jump to waggle run N |
| `A` | Toggle ground-truth annotations |
| `P` | Toggle predictions |
| `Z` | Cycle zoom: 1× → 2× → 4× → 8× |
| `M` | Toggle model view |
| `I` | Toggle pipeline inspector |
| `N` | New ground-truth annotation |
| `Delete` | Delete selected annotation |
| `↓` / `↑` | Next / previous prediction (Predictions tab) |
| `Enter` | Accept the selected prediction into the ground truth (Predictions tab), or save the edited run |
| `E` | Adjust the selected prediction, then add it (Predictions tab) |
| Drag on the video | Correct the direction of the selected run |
| Pinch on the trackpad | Zoom in or out at the pointer |
| Two fingers on the trackpad | Move the visible part of the video |
| Double-click | Zoom in on a spot of the video |
| `Escape` | Cancel annotation editing, or deselect the prediction |
| `R` | Random recording |

Shortcuts are ignored while typing in the search box.

## Annotation states

- **Solid** — the frame is within `[waggle_start, waggle_end]`
- **Ghost** (semi-transparent) — the frame is within the one-second padding around the run, showing
  where the bee will appear or last appeared
- **Hidden** — outside the padding window
