"""E. Per-episode action metrics with IQR outlier flags.

compute_episode_metrics and detect_outliers are ported unchanged from
`lerobot-dataset-quality` by Stefano Maestri (huggingface/lerobot PR #3762,
Apache-2.0), so the numbers match that tool. See NOTICE.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from episode_audit.core import PASS, SKIP, WARN, Check
from episode_audit.report import svg_bars


def group_actions_by_episode(ds: dict) -> dict[int, np.ndarray]:
    """Per-episode action arrays, ordered by frame_index (same as the lerobot tool)."""
    action, ep_col, fi = ds["action"], ds["episode_index"], ds["frame_index"]
    actions_by_ep = {}
    for ep in np.unique(ep_col):
        idx = np.nonzero(ep_col == ep)[0]
        if fi is not None:
            idx = idx[np.argsort(fi[idx], kind="stable")]
        actions_by_ep[int(ep)] = action[idx]
    return actions_by_ep


def compute_episode_metrics(actions: np.ndarray, episode_index: int, fps: float) -> dict:
    """Compute deterministic quality metrics from one episode's actions array of shape (T, action_dim)."""
    n_frames = len(actions)
    metrics = {
        "episode": episode_index,
        "n_frames": int(n_frames),
        "duration_s": round(n_frames / fps, 2),
        "median_jerk": 0.0,
        "p95_jerk": 0.0,
        "max_velocity": 0.0,
        "static_fraction": 0.0,
        "final_action": actions[-1].tolist() if n_frames > 0 else [],
    }
    if n_frames < 3:
        return metrics

    velocities = np.diff(actions, axis=0)  # (T-1, action_dim)
    jerk = np.diff(velocities, axis=0)  # (T-2, action_dim)

    # Median is robust to isolated spikes from quick corrections; p95 captures those spikes instead.
    jerk_magnitude = np.linalg.norm(jerk, axis=1)
    metrics["median_jerk"] = round(float(np.median(jerk_magnitude)), 5)
    metrics["p95_jerk"] = round(float(np.percentile(jerk_magnitude, 95)), 5)

    velocity_magnitude = np.linalg.norm(velocities, axis=1)
    metrics["max_velocity"] = round(float(np.max(velocity_magnitude)), 4)

    # A frame is "static" when it moves less than 5% of the median active velocity.
    active_vels = velocity_magnitude[velocity_magnitude > 1e-6]
    if len(active_vels) > 0:
        static_threshold = 0.05 * np.median(active_vels)
        metrics["static_fraction"] = round(float(np.mean(velocity_magnitude < static_threshold)), 3)
    else:
        metrics["static_fraction"] = 1.0

    return metrics


def detect_outliers(metrics: list[dict], k_iqr: float = 1.5) -> dict[int, set[str]]:
    """Flag episodes that are outliers on any metric using the IQR rule.

    Returns a dict mapping episode index to the set of flags raised for it (e.g. "duration_high").
    """
    outliers: dict[int, set[str]] = defaultdict(set)

    def iqr_outliers(values: list[float], episodes: list[int], name: str, direction: str = "both") -> None:
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - k_iqr * iqr, q3 + k_iqr * iqr
        for v, ep in zip(values, episodes, strict=True):
            if direction in ("both", "high") and v > hi:
                outliers[ep].add(f"{name}_high")
            if direction in ("both", "low") and v < lo:
                outliers[ep].add(f"{name}_low")

    eps = [m["episode"] for m in metrics]
    iqr_outliers([m["n_frames"] for m in metrics], eps, "duration")
    iqr_outliers([m["median_jerk"] for m in metrics], eps, "jerk", "high")
    iqr_outliers([m["p95_jerk"] for m in metrics], eps, "spike_jerk", "high")
    iqr_outliers([m["max_velocity"] for m in metrics], eps, "max_vel", "high")
    iqr_outliers([m["static_fraction"] for m in metrics], eps, "static", "high")

    # End-pose consistency: distance of each episode's final action from the across-episode mean.
    finals = [m["final_action"] for m in metrics if m["final_action"]]
    final_eps = [m["episode"] for m in metrics if m["final_action"]]
    if finals:
        finals_arr = np.array(finals)
        distances = np.linalg.norm(finals_arr - np.mean(finals_arr, axis=0), axis=1)
        iqr_outliers(distances.tolist(), final_eps, "final_state", "high")

    return dict(outliers)


def evaluate_episode_quality(ds: dict, k_iqr: float = 1.5) -> dict | None:
    """Per-episode metrics plus IQR outlier flags. None when the dataset has no action feature."""
    if ds["action"] is None or ds["episode_index"] is None:
        return None
    actions_by_ep = group_actions_by_episode(ds)
    metrics = [compute_episode_metrics(actions_by_ep[ep], ep, ds["fps"]) for ep in sorted(actions_by_ep)]
    outliers = detect_outliers(metrics, k_iqr=k_iqr)
    return {"metrics": metrics, "outliers": {ep: sorted(flags) for ep, flags in outliers.items()}}


def check_episode_quality(report: dict | None, k_iqr: float, top_bad: int) -> Check:
    if report is None:
        return Check("Episode quality outliers (IQR)", SKIP, "Dataset has no 'action' feature")
    metrics, outliers = report["metrics"], report["outliers"]

    def agg(key: str, fmt: str, scale: float = 1.0) -> str:
        v = np.array([m[key] for m in metrics], dtype=np.float64) * scale
        return f"{v.mean():{fmt}} ± {v.std():{fmt}} ({v.min():{fmt}}–{v.max():{fmt}})"

    flag_counts: dict[str, int] = defaultdict(int)
    for flags in outliers.values():
        for flag in flags:
            flag_counts[flag] += 1

    details = [
        f"Duration: {agg('duration_s', '.1f')} s · Frames: {agg('n_frames', '.0f')}",
        f"Median jerk: {agg('median_jerk', '.4f')} · Max velocity: {agg('max_velocity', '.3f')} · "
        f"Static fraction: {agg('static_fraction', '.1f', 100)} %",
        f"IQR multiplier k = {k_iqr} (lower = stricter).",
    ]
    if flag_counts:
        details.append(
            "Flag counts: " + ", ".join(f"{f} ({c})" for f, c in sorted(flag_counts.items(), key=lambda x: -x[1]))
        )

    ranked = sorted(outliers.items(), key=lambda x: -len(x[1]))[:top_bad]
    eps = [m["episode"] for m in metrics]
    return Check(
        "Episode quality outliers (IQR)",
        WARN if outliers else PASS,
        f"{len(outliers)} of {len(metrics)} episodes are an outlier on at least one metric"
        if outliers
        else "No outlier episodes flagged — dataset looks consistent",
        details=details,
        flagged_episodes=sorted(outliers),
        table=[[str(ep), str(len(flags)), ", ".join(flags)] for ep, flags in ranked] or None,
        table_header=["episode", "#flags", "flags"],
        svg=svg_bars([m["median_jerk"] for m in metrics], eps, set(outliers), "Median action jerk per episode"),
    )
