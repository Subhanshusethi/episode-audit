"""A. Structural integrity: is the dataset itself well-formed?"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from episode_audit.core import FAIL, PASS, SKIP, WARN, Check, video_fps, video_frame_count, video_segments
from episode_audit.report import svg_bars


def check_summary(ds: dict) -> Check:
    n_ep, n_fr, ep_len = ds["total_episodes"], ds["total_frames"], ds["ep_length"]
    return Check(
        "Dataset summary",
        PASS,
        f"{n_ep} episodes · {n_fr} frames · {ds['fps']:.0f} fps · "
        f"{len(ds['cameras'])} cameras ({', '.join(ds['cameras']) or 'none'}) · "
        f"{len(ds['joint_names'])} joints ({ds['unit']})",
        details=[
            f"Total duration: {n_fr / ds['fps'] / 60:.1f} min",
            f"Mean episode length: {ep_len.mean():.0f} frames ({ep_len.mean() / ds['fps']:.1f}s)",
        ],
    )


def check_numeric(ds: dict) -> Check:
    bad = []
    for key in ("state", "action"):
        arr = ds[key]
        if arr is not None and not np.isfinite(arr).all():
            bad.append(f"{key}: {int((~np.isfinite(arr)).sum())} non-finite values")
    return Check(
        "Numeric validity (NaN/Inf)",
        FAIL if bad else PASS,
        "Non-finite values found — dataset is unusable as-is" if bad else "No NaN or Inf in state/action",
        details=bad,
    )


def check_frame_ordering(ds: dict) -> Check:
    issues = []
    if ds["frame_index"] is not None and ds["episode_index"] is not None:
        ep_col, fi = ds["episode_index"], ds["frame_index"]
        for ep in np.unique(ep_col):
            if not np.all(np.diff(fi[ep_col == ep]) == 1):
                issues.append(int(ep))
    return Check(
        "Frame ordering",
        FAIL if issues else PASS,
        f"{len(issues)} episode(s) have non-sequential frame_index"
        if issues
        else "frame_index is strictly sequential inside every episode",
        flagged_episodes=issues,
    )


def check_duration(ds: dict) -> Check:
    ep_len = ds["ep_length"]
    med = float(np.median(ep_len))
    short = [int(ds["ep_index"][i]) for i, L in enumerate(ep_len) if L < 0.5 * med]
    long_ = [int(ds["ep_index"][i]) for i, L in enumerate(ep_len) if L > 2.0 * med]
    flagged = short + long_
    return Check(
        "Episode duration outliers",
        WARN if flagged else PASS,
        f"{len(flagged)} episode(s) far from the median length ({med:.0f} frames)"
        if flagged
        else f"All episodes within 0.5x-2x of median length ({med:.0f} frames)",
        details=([f"Unusually short (<50% of median): {short}"] if short else [])
        + ([f"Unusually long (>200% of median): {long_}"] if long_ else []),
        flagged_episodes=flagged,
        svg=svg_bars(
            [float(x) for x in ep_len], [int(e) for e in ds["ep_index"]], set(flagged), "Episode length (frames)"
        ),
    )


def check_timing(ds: dict, gap_factor: float = 2.5) -> Check:
    """Timestamps should advance by 1/fps every frame.

    Catches dropped frames (a gap), duplicated/reordered frames (dt <= 0) and episodes
    whose timestamps run at a different rate than the declared fps.
    """
    ts, ep_col = ds["timestamp"], ds["episode_index"]
    if ts is None or ep_col is None:
        return Check("Timestamp consistency", SKIP, "Dataset has no timestamp column")
    period = 1.0 / ds["fps"]
    rows, flagged = [], []
    for ep in np.unique(ep_col):
        t = ts[ep_col == ep]
        if len(t) < 3:
            continue
        dt = np.diff(t)
        problems = []
        n_back = int((dt <= 0).sum())
        n_gap = int((dt > gap_factor * period).sum())
        rate = 1.0 / float(np.median(dt)) if np.median(dt) > 0 else float("nan")
        if n_back:
            problems.append(f"{n_back} non-increasing step(s)")
        if n_gap:
            problems.append(f"{n_gap} gap(s), largest {dt.max() * 1000:.0f} ms")
        if not np.isfinite(rate) or abs(rate - ds["fps"]) > 0.05 * ds["fps"]:
            problems.append(f"runs at {rate:.1f} fps, dataset says {ds['fps']:.0f}")
        if problems:
            flagged.append(int(ep))
            rows.append([str(int(ep)), "; ".join(problems)])
    return Check(
        "Timestamp consistency",
        FAIL if flagged else PASS,
        f"{len(flagged)} episode(s) with timestamp gaps or a wrong frame rate"
        if flagged
        else f"Timestamps advance by 1/{ds['fps']:.0f} s in every episode",
        details=[
            "A gap means frames were dropped during recording; a different rate means the episode was "
            "recorded or resampled at another fps than the dataset declares. Either way the time between "
            "frames the policy learns from is wrong for that episode."
        ]
        if flagged
        else [
            "Note: many converters write timestamps as frame_index / fps, which always passes this check. "
            "The video frame-rate check below looks at the encoded videos instead."
        ],
        flagged_episodes=flagged,
        table=rows or None,
        table_header=["episode", "problem"],
    )


def check_videos(ds: dict) -> Check:
    """Every camera must hold exactly total_frames frames, encoded at the dataset fps."""
    expected = ds["total_frames"]
    if not ds["cameras"]:
        return Check("Per-camera video frames & fps", SKIP, "Dataset has no video features")
    rows, problems, notes = [], [], []
    for cam in ds["cameras"]:
        segs = video_segments(ds, cam)
        files = [f for f, _, _ in segs]
        if not files:
            problems.append(cam)
            rows.append([cam, "0", "0", str(expected), "—", "MISSING (no video files)"])
            continue
        counts = [video_frame_count(f) for f in files]
        if all(c < 0 for c in counts):
            rows.append([cam, str(len(files)), "?", str(expected), "?", "ffprobe unavailable"])
            continue
        rates = sorted({round(r, 2) for r in (video_fps(f) for f in files) if r})
        bad_rate = [r for r in rates if abs(r - ds["fps"]) > 0.02 * ds["fps"]]
        status = []
        if all(limit is not None for _, _, limit in segs):
            # one file per episode: each must cover its episode; one trailing extra frame is common
            # and harmless because frames are looked up by timestamp.
            short = sum(1 for c, (_, _, n) in zip(counts, segs, strict=True) if c < n)
            extra = sum(1 for c, (_, _, n) in zip(counts, segs, strict=True) if c > n + 1)
            plus_one = sum(1 for c, (_, _, n) in zip(counts, segs, strict=True) if c == n + 1)
            if len(files) != len(ds["ep_index"]):
                status.append(f"MISMATCH ({len(files)} files for {len(ds['ep_index'])} episodes)")
            if short:
                status.append(f"MISMATCH ({short} episode video(s) shorter than the episode)")
            if extra:
                status.append(f"MISMATCH ({extra} episode video(s) >1 frame longer than the episode)")
            if plus_one:
                notes.append(f"{cam}: {plus_one} episode video(s) hold one extra trailing frame (harmless).")
            total = sum(c for c in counts if c > 0)
        else:
            total = sum(c for c in counts if c > 0)
            if total != expected:
                status.append(f"MISMATCH ({total - expected:+d} frames)")
        if bad_rate:
            status.append(f"MISMATCH (encoded at {bad_rate} fps)")
        if status:
            problems.append(cam)
        rows.append(
            [
                cam,
                str(len(files)),
                str(total),
                str(expected),
                ", ".join(f"{r:g}" for r in rates) or "?",
                "; ".join(status) or "OK",
            ]
        )
    return Check(
        "Per-camera video frames & fps",
        FAIL if problems else PASS,
        f"Frame count or frame rate mismatch on: {', '.join(problems)}"
        if problems
        else f"All {len(ds['cameras'])} cameras contain {expected} frames at {ds['fps']:.0f} fps",
        details=(
            [
                "Missing or short videos mean some frames have no image. If a camera was encoded at a "
                "different rate than the dataset, images and joint states drift apart over each episode; "
                "a common cause is a converter that picks the dataset fps from the slowest recording, "
                "which resamples everything to that rate. Find the slow recording and exclude it."
            ]
            if problems
            else []
        )
        + notes,
        table=rows,
        table_header=["camera", "video files", "frames in video", "frames expected", "video fps", "status"],
    )


def check_raw_coverage(ds: dict, raw_dir: Path, pattern: str = "*.mcap") -> Check:
    """Every raw recording should have produced exactly one episode."""
    raw_files = sorted(raw_dir.rglob(pattern))
    n_raw, n_ep = len(raw_files), ds["total_episodes"]
    if n_raw == 0:
        return Check("Raw recording coverage", SKIP, f"No {pattern} files found under {raw_dir}")
    missing = n_raw - n_ep
    return Check(
        "Raw recording coverage",
        FAIL if missing else PASS,
        f"{missing} raw recording(s) produced no episode — {n_raw} raw files but only {n_ep} episodes"
        if missing
        else f"All {n_raw} raw recordings converted to an episode",
        details=[
            "A recording is usually dropped silently when one of the topics the converter needs (for "
            "example an arm's command topic) never publishes during it. Check the conversion log for "
            "recordings that produced 0 frames. Raw files are matched to episodes by sorted order, so the "
            "dropped one is not necessarily the last."
        ]
        if missing
        else [],
    )
