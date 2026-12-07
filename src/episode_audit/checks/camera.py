"""C. Camera integrity: corrupted frames, frozen streams, filmstrips."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from episode_audit.core import PASS, WARN, Check, format_ranges, video_frame_count, video_segments

THUMB_FRACTIONS = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)


def scan_camera(
    ds: dict, cam: str, want_thumbs: set[int], quiet: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """One decode pass: mean abs frame differences + requested thumbnails.

    Returns (diffs, frame_idx, skip, thumbs): diffs[k] is the change from frame
    frame_idx[k]-1 to frame_idx[k]; skip[k] is the change from frame_idx[k]-1 to
    frame_idx[k]+1, stepping over frame_idx[k] (NaN where unavailable). Diffs that span
    an episode boundary are excluded: adjacent episodes are unrelated scenes.
    """
    import cv2

    boundaries = {int(x) for x in ds["ep_start"]}
    diffs: list[float] = []
    idx: list[int] = []
    skip: list[float] = []
    thumbs: dict[int, np.ndarray] = {}
    prev = prev2 = None
    g = 0
    for vf, start, limit in video_segments(ds, cam):
        if start is not None:
            g, prev, prev2 = start, None, None
        cap = cv2.VideoCapture(str(vf))
        n_read = 0
        while limit is None or n_read < limit:
            ok, frame = cap.read()
            if not ok:
                break
            n_read += 1
            small = cv2.resize(frame, (160, 120)).astype(np.int16)
            if prev is not None and g not in boundaries:
                diffs.append(float(np.abs(small - prev).mean()))
                idx.append(g)
                skip.append(float("nan"))
                if prev2 is not None and len(idx) >= 2 and idx[-2] == g - 1:
                    skip[-2] = float(np.abs(small - prev2).mean())
            prev2, prev = (prev, small) if g not in boundaries else (None, small)
            if g in want_thumbs:
                thumbs[g] = cv2.resize(frame, (192, 144))
            g += 1
            if not quiet and g % 5000 == 0:
                print(f"    {cam}: {g} frames…", flush=True)
        cap.release()
    return np.array(diffs), np.array(idx, dtype=np.int64), np.array(skip), thumbs


def find_spikes(diffs: np.ndarray, idx: np.ndarray, skip: np.ndarray, spike_threshold: float) -> list[int]:
    """Frames that look like neither neighbour while the neighbours look like each other.

    A garbled or torn frame c is a one-off: the jumps c-1→c and c→c+1 are both abnormally
    large, yet c-1 and c+1 are close (the scene itself did not change). Fast motion, uneven
    capture timing or a skipped frame make c-1→c+1 large too, so they are not flagged.
    """
    if len(diffs) < 3:
        return []
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med))) + 1e-6
    thr = med + spike_threshold * mad
    out = []
    for k in range(len(diffs) - 1):
        if idx[k + 1] != idx[k] + 1 or not np.isfinite(skip[k]):
            continue
        d_in, d_out = diffs[k], diffs[k + 1]
        if d_in > thr and d_out > thr and skip[k] < 0.5 * min(d_in, d_out):
            out.append(int(idx[k]))
    return out


def repeated_fraction_by_episode(
    ds: dict, diffs: np.ndarray, idx: np.ndarray, freeze_eps: float, max_run: int = 5
) -> dict[int, float]:
    """Share of frames in each episode that repeat the previous frame, in short scattered runs.

    Runs longer than `max_run` frames are a dropout, which the frozen-stream check reports, so
    they are left out here.
    """
    still = diffs < freeze_eps
    if still.any():
        # Drop long runs, plus a margin around them: compression often splits one freeze into a
        # long run and a few short fragments next to it.
        edges = np.flatnonzero(np.diff(np.r_[0, still.astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if b - a > max_run:
                still[max(0, a - 2 * max_run) : b + 2 * max_run] = False
    out: dict[int, float] = {}
    for i, ep in enumerate(ds["ep_index"]):
        s, L = int(ds["ep_start"][i]), int(ds["ep_length"][i])
        lo, hi = np.searchsorted(idx, s + 1), np.searchsorted(idx, s + L)
        if hi - lo >= 10:
            out[int(ep)] = float(still[lo:hi].mean())
    return out


def find_frozen_runs(
    diffs: np.ndarray,
    idx: np.ndarray,
    state: np.ndarray | None,
    min_len: int,
    freeze_eps: float,
    min_motion: float,
) -> list[tuple[int, int, float]]:
    """Runs of (near-)identical consecutive frames during which the robot was moving.

    A camera that stops delivering new frames is usually forward-filled by the recorder or
    converter, so the video shows the same image repeated while the joint states keep
    changing. A still image while the robot is also still is normal and is not reported.
    Returns (first_global_frame, length, joint_motion) for each run.
    """
    runs: list[tuple[int, int, float]] = []
    still = diffs < freeze_eps
    i, n = 0, len(diffs)
    while i < n:
        if not still[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and still[j + 1] and idx[j + 1] == idx[j] + 1:
            j += 1
        length = j - i + 2  # i..j are diffs, so the frozen image spans j-i+2 frames
        if length >= min_len:
            g0, g1 = int(idx[i]) - 1, int(idx[j])
            motion = 0.0
            if state is not None and g1 < len(state):
                seg = state[g0 : g1 + 1]
                motion = float((seg.max(axis=0) - seg.min(axis=0)).max())
            if state is None or motion >= min_motion:
                runs.append((g0, length, motion))
        i = j + 1
    return runs


def ep_of(ds: dict, global_frame: int) -> int:
    return int(ds["ep_index"][np.searchsorted(ds["ep_start"], global_frame, side="right") - 1])


def check_cameras(
    ds: dict,
    cameras: list[str],
    spike_threshold: float,
    freeze_eps: float,
    min_freeze_s: float,
    quiet: bool,
    max_repeat: float = 0.03,
) -> tuple[list[Check], dict, dict[str, dict[int, np.ndarray]]]:
    """Corruption, frozen-stream and delivered-frame-rate scans in one decode pass per camera.

    Returns ([corruption, frozen, frame_rate], flagged_by_cam, thumbs_by_cam).
    """
    want: set[int] = set()
    for i in range(len(ds["ep_index"])):
        s, L = int(ds["ep_start"][i]), int(ds["ep_length"][i])
        want.update(int(s + L * f) for f in THUMB_FRACTIONS)

    min_len = max(5, int(round(min_freeze_s * ds["fps"])))
    min_motion = 0.05 * ds["unit_scale"]  # ~3° on the most-moving joint

    spike_rows, frozen_rows, rate_rows = [], [], []
    slow_eps: set[int] = set()
    spikes_by_cam: dict[str, dict[int, list[int]]] = {}
    thumbs_by_cam: dict[str, dict[int, np.ndarray]] = {}
    frozen_eps: set[int] = set()
    for cam in cameras:
        if not quiet:
            print(f"  scanning {cam}…", flush=True)
        diffs, idx, skip, thumbs = scan_camera(ds, cam, want if cam == cameras[0] else set(), quiet)
        thumbs_by_cam[cam] = thumbs

        by_ep: dict[int, list[int]] = {}
        for gf in find_spikes(diffs, idx, skip, spike_threshold):
            by_ep.setdefault(ep_of(ds, gf), []).append(gf)
        spikes_by_cam[cam] = by_ep
        spike_rows.append(
            [
                cam,
                str(sum(len(v) for v in by_ep.values())),
                ", ".join(f"{e} ({len(v)})" for e, v in sorted(by_ep.items())) or "—",
            ]
        )

        rep = repeated_fraction_by_episode(ds, diffs, idx, freeze_eps, max_run=min_len - 1)
        slow = sorted(ep for ep, f in rep.items() if f > max_repeat)
        if slow:
            slow_eps.update(slow)
            fr = np.array([rep[e] for e in slow])
            rate_rows.append(
                [
                    cam,
                    f"{len(slow)}: {format_ranges(slow)}",
                    f"{fr.mean() * 100:.1f}% ({fr.min() * 100:.0f}–{fr.max() * 100:.0f}%)",
                    f"≈{ds['fps'] * (1 - fr.mean()):.0f} fps",
                ]
            )
        for g0, length, motion in find_frozen_runs(diffs, idx, ds["state"], min_len, freeze_eps, min_motion):
            ep = ep_of(ds, g0)
            frozen_eps.add(ep)
            local = g0 - int(ds["ep_start"][list(ds["ep_index"]).index(ep)])
            frozen_rows.append(
                [cam, str(ep), str(local), f"{length} ({length / ds['fps']:.2f} s)", f"{motion:.3f} {ds['unit']}"]
            )

    n_spikes = sum(len(v) for by_ep in spikes_by_cam.values() for v in by_ep.values())
    spike_eps = sorted({e for by_ep in spikes_by_cam.values() for e in by_ep})
    corruption = Check(
        "Image corruption scan",
        WARN if n_spikes else PASS,
        f"{n_spikes} suspicious frame(s) across {len(spike_eps)} episode(s)"
        if n_spikes
        else "No corrupted-looking frames detected in any camera",
        details=[
            "A frame is flagged when it differs sharply from both neighbours while the neighbours match each "
            "other: a one-off garbled or torn frame. Confirm the flagged frames below."
        ]
        if n_spikes
        else [],
        flagged_episodes=spike_eps,
        table=spike_rows,
        table_header=["camera", "suspicious frames", "episodes (count)"],
    )
    frozen = Check(
        "Frozen camera stream",
        WARN if frozen_rows else PASS,
        f"{len(frozen_rows)} frozen stretch(es) in {len(frozen_eps)} episode(s): the image stops changing "
        "while the robot keeps moving"
        if frozen_rows
        else f"No camera freezes for ≥{min_len} frames while the robot is moving",
        details=[
            "The camera stopped delivering new frames (USB/network dropout, a stalled driver) and the "
            "recorder repeated the last image. For those frames the policy is trained to act on a stale "
            "picture. A few frames is harmless; long or repeated freezes are worth fixing at the camera "
            "and removing from the data.",
            f"Rule: ≥{min_len} consecutive frames with mean pixel change < {freeze_eps:g} while some joint "
            f"moves ≥ {min_motion:.3f} {ds['unit']}.",
        ]
        if frozen_rows
        else [],
        flagged_episodes=sorted(frozen_eps),
        table=frozen_rows[:40] or None,
        table_header=["camera", "episode", "starts at frame", "frozen frames", "joint motion meanwhile"],
    )
    rate = Check(
        "Camera delivered frame rate",
        WARN if rate_rows else PASS,
        f"{len(rate_rows)} camera(s) delivered fewer than {ds['fps']:.0f} new frames/s in "
        f"{len(slow_eps)} episode(s); the gaps were filled with repeated frames"
        if rate_rows
        else f"Every camera delivers a new image every frame (repeated frames ≤ {max_repeat * 100:.0f}%)",
        details=[
            "The video holds the declared number of frames, but some are exact copies of the previous one: "
            "the camera could not keep up (USB bandwidth, exposure time, a busy capture thread) and the "
            "recorder repeated the last image. Each repeat pairs a stale image with a fresh joint state. "
            "Mostly harmless for training, but it shows the camera rate isn't reliable, and it tends to "
            "affect whole sessions. Contiguous episode ranges usually point to one recording session.",
        ]
        if rate_rows
        else [],
        table=rate_rows or None,
        table_header=["camera", "episodes affected", "repeated frames (mean, range)", "delivered rate"],
    )
    return [corruption, frozen, rate], spikes_by_cam, thumbs_by_cam


def extract_global_frames(ds: dict, cam: str, global_idx: list[int], out_dir: Path) -> dict[int, Path]:
    """Extract specific global frame indices from a camera's video file(s) via ffmpeg."""
    if not global_idx:
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[int, Path] = {}
    offset = 0
    for fi, (vf, start, limit) in enumerate(video_segments(ds, cam)):
        if start is not None:
            offset, cnt = start, limit
        else:
            cnt = video_frame_count(vf)
        local = [(g, g - offset) for g in global_idx if offset <= g < offset + cnt]
        if local:
            expr = "+".join(f"eq(n\\,{loc})" for _, loc in local)
            pat = str(out_dir / f"{cam}_f{fi}_%04d.png")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(vf),
                    "-vf",
                    f"select='{expr}'",
                    "-vsync",
                    "0",
                    "-q:v",
                    "3",
                    pat,
                    "-loglevel",
                    "error",
                ],
                check=False,
            )
            for i, (g, _) in enumerate(sorted(local, key=lambda x: x[1]), start=1):
                p = out_dir / f"{cam}_f{fi}_{i:04d}.png"
                if p.exists():
                    result[g] = p
        offset += cnt
    return result
