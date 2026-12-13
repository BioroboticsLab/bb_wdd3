"""Corrected validation labels: the CSV labels plus the viewer's edits (gt_overrides.json), via merge_annotations.

corrected_truth()  -> {video: [dance dicts]}, same format as deduplicate_gt_dances, so scoring code needs no change
ignored_runs()     -> runs omitted from val (exclusion csv, and ignore_run in the review notes)
drop_ignored_predictions() -> predictions sitting on an ignored run, removed so they count as neither hit nor false positive
Review notes: drop_clip removes the whole video, ignore_run / delete_run one run (a prediction on a
deleted run counts as false, on an ignored run it does not count). Nothing is written."""
import os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from viewer.gt_overrides import load_overrides, merge_annotations
from src.utils.dance_eval import deduplicate_gt_dances

NAME = re.compile(r'^(.*)_(\d+)_(\d+)((?:_(?:ds)?\d+fps)*)\.mp4$')
recording = lambda v: v.rsplit('.mp4', 1)[0].split('_ds')[0].rsplit('_', 2)[0]


def parse(v):
    m = NAME.match(v)
    return (m.group(1), int(m.group(2)), m.group(4)) if m else (v, 0, '')      # recording, width, fps tag


def scaled_overrides(path, videos, log):
    """Overrides re-keyed to the video copies in `videos`; positions scaled by the width ratio.
    Copies with another frame rate are skipped (frame numbers would need rescaling)."""
    ov, out = load_overrides(path), {v: dict(added=[], modified={}, deleted=[]) for v in videos}
    for kind in ('added', 'modified', 'deleted'):
        for src, items in ov[kind].items():
            base, w, tag = parse(src)
            hit = [v for v in videos if parse(v)[0] == base and parse(v)[2] == tag]
            if not hit:
                log.append(f'SKIP {kind} {src[:60]}: no val copy with the same name and frame rate')
                continue
            dst, k = hit[0], parse(hit[0])[1] / w if w else 1.0
            if kind == 'added':
                out[dst]['added'] += [dict(r, x=r['x'] * k, y=r['y'] * k) for r in items]
            elif kind == 'modified':
                out[dst]['modified'].update({rid: dict(f, **{a: f[a] * k for a in ('x', 'y') if a in f}) for rid, f in items.items()})
            else:
                out[dst]['deleted'] += items
    return out


def excluded(videos, excluded_csv):
    """{(video, run_id)} listed in the exclusion csv (columns recording, waggle_run_id)."""
    skip = set()
    for _, e in pd.read_csv(excluded_csv).iterrows():
        skip |= {(v, int(e.waggle_run_id)) for v in videos if recording(v) == e.recording}
    return skip


def review(videos, notes_csv):
    """(dropped videos, ignored {(video, run)}, deleted {(video, run)}) from the review notes."""
    drop, runs = set(), dict(ignore_run=set(), delete_run=set())
    if notes_csv:
        for _, e in pd.read_csv(notes_csv).iterrows():
            hit = [v for v in videos if recording(v) == e.recording]
            if e.action == 'drop_clip':
                drop |= set(hit)
            elif e.action in runs:
                runs[e.action] |= {(v, int(e.waggle_run_id)) for v in hit}
    return drop, runs['ignore_run'], runs['delete_run']


def corrected_truth(csv_path, overrides_path, shift_px=0.0, excluded_csv=None, log=None, notes_csv=None):
    """Labels with the viewer's added / modified / deleted runs applied; excluded runs are left out.
    shift_px moves added or moved runs along their direction (the CSV uses the mean position over the run,
    the viewer the first window); the match thresholds are about 55 px or more, so 0 is fine."""
    log = [] if log is None else log
    df = pd.read_csv(csv_path)
    truth = deduplicate_gt_dances(df)                      # scoring convention (mean position)
    videos = list(truth)
    ovs = scaled_overrides(overrides_path, videos, log) if overrides_path else {}
    skip = excluded(videos, excluded_csv) if excluded_csv else set()
    drop, ignore, delete = review(videos, notes_csv)
    skip |= ignore | delete
    out = {}
    for v in videos:
        if v in drop:
            log.append(f'DROPPED clip {v[:40]}')
            continue
        first = df[(df.video_name == v) & (df.waggle == 1)].groupby('waggle_run_id').first()
        csv_runs = [dict(run_id=int(i), x=r.x1, y=r.y1, dir_x=r.direction_x, dir_y=r.direction_y,
                         waggle_start=int(r.waggle_start), waggle_end=int(r.waggle_end)) for i, r in first.iterrows()]
        sidecar = {k: {} for k in ('added', 'modified', 'deleted')}
        if v in ovs:
            sidecar = {k: {v: ovs[v][k]} for k in sidecar}
        old = {d['waggle_run_id']: d for d in truth[v]}
        base = {r['run_id']: r for r in csv_runs}
        res = []
        for r in merge_annotations(csv_runs, sidecar, v):
            if (v, r['run_id']) in skip:
                log.append(f'EXCLUDED {v[:40]} run {r["run_id"]}')
                continue
            same = r['run_id'] in base and all(r[a] == base[r['run_id']][a] for a in r if a in base[r['run_id']])
            if same:                                       # untouched: keep the scoring labels exactly
                res.append(old[r['run_id']])
                continue
            d = np.array([r['dir_x'], r['dir_y']], float)
            pos = np.array([r['x'], r['y']]) + shift_px * d / (np.linalg.norm(d) + 1e-8)
            res.append(dict(position=[float(pos[0]), float(pos[1])], direction=[float(r['dir_x']), float(r['dir_y'])],
                            temporal_offsets=[float(r['waggle_start']), float(r['waggle_end'])],
                            waggle_run_id=int(r['run_id']), n_windows=1))
        out[v] = res
    return out


def ignored_runs(csv_path, excluded_csv, notes_csv=None):
    """{video: [dance dicts]} of the excluded runs (scoring labels)."""
    truth = deduplicate_gt_dances(pd.read_csv(csv_path))
    skip, out = excluded(list(truth), excluded_csv) | review(list(truth), notes_csv)[1], {}
    for v, rid in skip:
        out.setdefault(v, []).extend(d for d in truth[v] if d['waggle_run_id'] == rid)
    return out


def drop_ignored_predictions(runs, ignored, res, fps, radius=0.135, slack_sec=0.5):
    """Remove predicted runs within `radius` (normalised, the loosest match threshold) of an ignored run
    and overlapping it in time (plus slack). Returns (runs, number removed)."""
    kept, dropped = {}, 0
    for v, preds in runs.items():
        h, w = res[v]
        slack = slack_sec * fps[v]
        ign = [(d['position'][0] / w, d['position'][1] / h, d['temporal_offsets']) for d in ignored.get(v, [])]
        keep = [p for p in preds if not any(
            np.hypot(p['position'][0] - x, p['position'][1] - y) <= radius
            and p['temporal_offsets'][0] <= t[1] + slack and p['temporal_offsets'][1] >= t[0] - slack for x, y, t in ign)]
        dropped += len(preds) - len(keep)
        kept[v] = keep
    return kept, dropped
