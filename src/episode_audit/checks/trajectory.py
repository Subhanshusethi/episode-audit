"""B. Joint / trajectory sanity: do the recorded states and actions make physical sense?

All angular thresholds are given in radians and scaled by ds["unit_scale"] for datasets
stored in degrees.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from episode_audit.core import FAIL, PASS, SKIP, WARN, Check, arm_of, format_ranges, gripper_indices
from episode_audit.report import svg_bars


def _deg(x: float, ds: dict) -> float:
    """Convert a value in dataset units to degrees, for display."""
    return float(x) * (180.0 / np.pi) / ds["unit_scale"] if ds["unit"] == "rad" else float(x)


def check_joint_steps(ds: dict, max_step: float) -> Check:
    state, action, ep_col = ds["state"], ds["action"], ds["episode_index"]
    if state is None or action is None:
        return Check("Joint step plausibility", SKIP, "Needs both observation.state and action")
    max_step *= ds["unit_scale"]
    same = ep_col[1:] == ep_col[:-1]
    ds_step = np.abs(np.diff(state, axis=0))[same]
    da_step = np.abs(np.diff(action, axis=0))[same]
    ep_of_step = ep_col[1:][same]

    worst_state, worst_action = ds_step.max(axis=0), da_step.max(axis=0)
    over = np.where((ds_step > max_step).any(axis=1))[0]
    flagged = sorted({int(e) for e in ep_of_step[over]})
    unit = ds["unit"]
    rows = [[n, f"{worst_state[i]:.4f}", f"{worst_action[i]:.4f}"] for i, n in enumerate(ds["joint_names"])]
    return Check(
        "Joint step plausibility",
        FAIL if flagged else PASS,
        f"{len(flagged)} episode(s) contain a single-frame jump above {max_step:g} {unit}"
        if flagged
        else f"No single-frame joint jump exceeds {max_step:g} {unit} (max seen: {worst_state.max():.4f})",
        details=[
            "A jump this large in one frame is not physically possible and usually means an encoder "
            "wraparound, a dropped/misaligned frame, or a unit error."
        ]
        if flagged
        else [],
        flagged_episodes=flagged,
        table=rows,
        table_header=["joint", f"max |Δstate| per frame ({unit})", f"max |Δaction| per frame ({unit})"],
    )


def check_action_lead(ds: dict, min_lead: float) -> Check:
    """Action should differ from the measured state — if it doesn't, the labels are degenerate."""
    state, action, ep_col = ds["state"], ds["action"], ds["episode_index"]
    if state is None or action is None or state.shape != action.shape:
        return Check("Action vs. state separation", SKIP, "Needs observation.state and action of the same shape")
    min_lead *= ds["unit_scale"]
    lead = np.abs(action - state).mean(axis=1)
    eps = [int(e) for e in np.unique(ep_col)]
    means = np.array([float(lead[ep_col == ep].mean()) for ep in eps])
    flagged = [eps[i] for i, m in enumerate(means) if m < min_lead]
    return Check(
        "Action vs. state separation",
        FAIL if flagged else PASS,
        f"{len(flagged)} episode(s) have action ≈ state (mean |action-state| < {min_lead:g}) — "
        "labels carry almost no information"
        if flagged
        else f"Action differs from state in every episode (dataset mean {means.mean():.4f} {ds['unit']})",
        details=[
            "When action is (nearly) a copy of the measured state, the policy is only being taught 'stay "
            "where you are'. Usual causes: the converter filled actions from the observed state, or the "
            "teleop command topic was not recorded."
        ]
        if flagged
        else [],
        flagged_episodes=flagged,
        svg=svg_bars(list(means), eps, set(flagged), f"Mean |action − state| per episode ({ds['unit']})"),
    )


def check_arm_activity(ds: dict, min_arm_ratio: float = 0.2) -> Check:
    state, ep_col, names = ds["state"], ds["episode_index"], ds["joint_names"]
    if state is None:
        return Check("Per-arm activity", SKIP, "Dataset has no observation.state")
    arms: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        arms.setdefault(arm_of(n), []).append(i)

    eps = [int(e) for e in np.unique(ep_col)]
    motion: dict[str, list[float]] = {a: [] for a in arms}
    for ep in eps:
        s = state[ep_col == ep]
        for a, idx in arms.items():
            motion[a].append(float((s[:, idx].max(axis=0) - s[:, idx].min(axis=0)).sum()))

    medians = {a: float(np.median(v)) for a, v in motion.items()}
    busiest = max(medians, key=lambda a: medians[a])
    busiest_med = medians[busiest]

    rows, flagged, details = [], [], []
    for a, vals in motion.items():
        v, med = np.array(vals), medians[a]
        dead = [eps[i] for i, x in enumerate(v) if med > 1e-6 and x < 0.1 * med]
        share = f"{med / busiest_med * 100:.0f}%" if busiest_med > 1e-6 else "—"
        rows.append([a, f"{med:.3f}", f"{v.min():.3f}", f"{v.max():.3f}", share, ", ".join(map(str, dead)) or "—"])
        if dead:
            flagged += dead
            details.append(
                f"'{a}' barely moves in episodes {dead} but moves normally elsewhere — possible teleop "
                "dropout or a stuck joint in those recordings."
            )

    # The per-episode test measures each arm against its OWN median, so an arm that is idle in
    # every episode looks consistent and passes. Compare arms against each other for that case.
    idle = [a for a in motion if a != busiest and busiest_med > 1e-6 and medians[a] < min_arm_ratio * busiest_med]
    for a in idle:
        details.append(
            f"'{a}' moves only {medians[a] / busiest_med * 100:.0f}% as much as '{busiest}' in the median "
            f"episode — it is effectively unused across the WHOLE dataset. Its joints still occupy action "
            f"dimensions the policy must regress, and because an idle joint's normalisation std is tiny, "
            f"small command-vs-actual offsets become large once normalised and can dominate the training "
            f"loss. Consider converting with only the arm that does the task."
        )

    status = WARN if (flagged or idle) else PASS
    if idle:
        summary = f"{len(idle)} arm(s) effectively unused across the dataset: {', '.join(idle)}"
        if flagged:
            summary += f"; {len(set(flagged))} episode(s) with a static arm"
    elif flagged:
        summary = f"{len(set(flagged))} episode(s) where one arm is unexpectedly static"
    else:
        summary = "Every arm moves consistently, and no arm is idle relative to the others"
    return Check(
        "Per-arm activity",
        status,
        summary,
        details=details,
        flagged_episodes=sorted(set(flagged)),
        table=rows,
        table_header=[
            "arm",
            f"median motion ({ds['unit']})",
            "min",
            "max",
            "% of busiest arm",
            "episodes <10% of median",
        ],
    )


def _start_states(ds: dict) -> tuple[list[int], np.ndarray]:
    state, ep_col = ds["state"], ds["episode_index"]
    eps = [int(e) for e in np.unique(ep_col)]
    return eps, np.array([state[ep_col == ep][0] for ep in eps])


def check_start_pose(ds: dict, min_dev: float, k_mad: float = 6.0) -> list[Check]:
    """Flag episodes whose FIRST frame is not the usual rest pose.

    Catches recordings that started late (arm already reaching, object already grasped).
    Length, jerk and end-pose metrics do not see this, but on the robot the policy always
    starts from rest, so these demos teach starts it will never see.

    Returns "Recording started mid-task" (2+ joints of one arm off, or a gripper in the
    wrong state: a hard failure) and "Start pose outliers" (milder, review only).
    """
    if ds["state"] is None:
        skip = Check("Start pose outliers", SKIP, "Dataset has no observation.state")
        return [skip, Check("Recording started mid-task", SKIP, skip.summary)]
    names = ds["joint_names"]
    min_dev *= ds["unit_scale"]
    eps, start = _start_states(ds)

    grip = gripper_indices(names)
    arm = [i for i in range(start.shape[1]) if i not in grip]

    # Robust z-score against the typical start, with an absolute floor because the rest pose
    # is often so repeatable that its MAD is ~0.
    med = np.median(start, axis=0)
    mad = 1.4826 * np.median(np.abs(start - med), axis=0)
    dev = np.abs(start - med)
    thr = np.maximum(k_mad * mad, min_dev)
    over = dev[:, arm] > thr[arm]

    # Grippers: flag a start in the "closed" half when most episodes start open (or vice versa).
    state = ds["state"]
    grip_bad: dict[int, list[str]] = defaultdict(list)
    for gi in grip:
        lo, hi = float(state[:, gi].min()), float(state[:, gi].max())
        if hi - lo < 0.005 * ds["unit_scale"]:
            continue
        mid = (lo + hi) / 2
        typical_open = np.median(start[:, gi]) > mid
        for r, ep in enumerate(eps):
            if (start[r, gi] > mid) != typical_open:
                grip_bad[ep].append(f"{names[gi]} starts {'closed' if typical_open else 'open'}")

    flagged, severe, rows = [], [], []
    for r, ep in enumerate(eps):
        bad_j = [arm[j] for j in np.flatnonzero(over[r])]
        if not bad_j and ep not in grip_bad:
            continue
        flagged.append(ep)
        per_arm: dict[str, int] = defaultdict(int)
        for i in bad_j:
            per_arm[arm_of(names[i])] += 1
        if ep in grip_bad or max(per_arm.values(), default=0) >= 2:
            severe.append(ep)
        worst = sorted(bad_j, key=lambda i: -dev[r, i])[:3]
        rows.append(
            [
                str(ep),
                "mid-task start" if ep in severe else "review",
                ", ".join(f"{names[i]} off by {_deg(dev[r, i], ds):.0f}°" for i in worst) or "—",
                "; ".join(grip_bad.get(ep, [])) or "—",
            ]
        )

    max_dev = [_deg(x, ds) for x in dev[:, arm].max(axis=1)] if arm else [0.0] * len(eps)
    mild = [ep for ep in flagged if ep not in severe]
    rule = (
        f"Rule: an arm joint more than max({k_mad:g}×MAD, {_deg(min_dev, ds):.0f}°) from the median start "
        "pose counts as off. 'Mid-task start' = 2+ joints of one arm off, or a gripper starting in the "
        "opposite state from most episodes."
    )
    pose = Check(
        "Start pose outliers",
        WARN if mild else PASS,
        f"{len(mild)} episode(s) start slightly away from the usual rest pose"
        if mild
        else (
            f"Every episode starts from the same rest pose (largest deviation {max(max_dev):.1f}°)"
            if not severe
            else "No mild start-pose deviations (severe ones are listed under 'Recording started mid-task')"
        ),
        details=[
            "One joint starts noticeably away from the usual rest pose. Usually harmless, but check these "
            "in the viewer.",
            rule,
        ]
        if mild
        else [],
        flagged_episodes=mild,
        table=rows or None,
        table_header=["episode", "severity", "largest arm-joint deviations at frame 0", "gripper"],
        svg=svg_bars(max_dev, eps, set(flagged), "Largest arm-joint deviation from the median start pose (°)"),
    )
    late = Check(
        "Recording started mid-task",
        FAIL if severe else PASS,
        f"{len(severe)} episode(s) start with the arm already partway through the task"
        if severe
        else "Every episode starts at rest (no late recording starts)",
        details=[
            "Recording most likely started late: at frame 0 the arm is already reaching (or already holding "
            "the object). On the robot the policy always starts from rest, so these demos teach a start it "
            "never sees, and an unusual start pose can become a shortcut feature the model uses instead of "
            "the cameras. Delete them, or trim their opening frames. Per-joint deviations are in the "
            "'Start pose outliers' table.",
            rule,
        ]
        if severe
        else [],
        flagged_episodes=severe,
    )
    return [pose, late]


def check_start_pose_clusters(ds: dict, min_sep: float, min_share: float = 0.15) -> Check:
    """Is the rest pose split into two groups (e.g. two recording sessions with different homes)?

    Each mild per-episode deviation looks harmless on its own, but when the home pose differs
    between groups of episodes the idle arm's parked pose tells the model which group it is
    in — a shortcut that has nothing to do with the cameras. This is a dataset-level property,
    so it does not flag episodes for deletion.
    """
    if ds["state"] is None:
        return Check("Start pose clusters", SKIP, "Dataset has no observation.state")
    names = ds["joint_names"]
    eps, start = _start_states(ds)
    n = len(eps)
    if n < 8:
        return Check("Start pose clusters", SKIP, f"Too few episodes ({n}) to look for clusters")
    min_sep *= ds["unit_scale"]
    min_group = max(3, int(np.ceil(min_share * n)))
    grip = set(gripper_indices(names))

    found = []  # (separation_deg, joint, low_eps, high_eps)
    for j in range(start.shape[1]):
        if j in grip:
            continue
        order = np.argsort(start[:, j])
        v = start[order, j]
        gaps = np.diff(v)
        # only consider splits that leave enough episodes on both sides
        valid = np.arange(min_group - 1, n - min_group)
        if len(valid) == 0:
            continue
        k = int(valid[np.argmax(gaps[valid])])
        gap = float(gaps[k])
        lo, hi = v[: k + 1], v[k + 1 :]
        spread = float(lo.std() + hi.std())
        if gap > min_sep and gap > 2.0 * spread:
            found.append(
                (
                    _deg(float(hi.mean() - lo.mean()), ds),
                    names[j],
                    [eps[i] for i in order[: k + 1]],
                    [eps[i] for i in order[k + 1 :]],
                )
            )

    if not found:
        return Check(
            "Start pose clusters",
            PASS,
            "The rest pose forms a single group — no sign of sessions with different home poses",
        )
    found.sort(key=lambda x: -x[0])
    rows = [
        [joint, f"{sep:.1f}°", f"{len(lo)}: {format_ranges(lo)}", f"{len(hi)}: {format_ranges(hi)}"]
        for sep, joint, lo, hi in found
    ]
    return Check(
        "Start pose clusters",
        WARN,
        f"Start pose splits into two groups on {len(found)} joint(s) "
        f"(largest separation {found[0][0]:.1f}° on {found[0][1]})",
        details=[
            "The episodes start from two distinct home poses — usually two recording sessions. If the "
            "groups also differ in what the robot does (e.g. which arm picks), the model can read the "
            "start pose instead of the cameras, and at deployment it will behave like whichever group "
            "your actual start pose resembles.",
            "Fix: record every session from one fixed home pose, or check that the policy behaves the "
            "same when started from each group's pose. Contiguous episode ranges in the table usually mean "
            "separate sessions.",
        ],
        table=rows,
        table_header=["joint", "separation", "group A (episodes)", "group B (episodes)"],
    )


def detect_grasps(ds: dict) -> tuple[dict[int, int | None], Check]:
    """Find the frame where the busiest gripper first closes. Returns {episode: local_frame|None}."""
    names, state, ep_col = ds["joint_names"], ds["state"], ds["episode_index"]
    grip = gripper_indices(names)
    if state is None or not grip:
        return {}, Check("Grasp event detection", SKIP, "No gripper joint found in joint names")

    travel = [float(state[:, i].max() - state[:, i].min()) for i in grip]
    gi = grip[int(np.argmax(travel))]
    tiny = 0.005 * ds["unit_scale"]

    grasps: dict[int, int | None] = {}
    for ep in np.unique(ep_col):
        f = state[ep_col == ep][:, gi]
        open_base, closed = float(np.median(f[:10])), float(f.min())
        rng = open_base - closed
        if rng < tiny:
            grasps[int(ep)] = None
            continue
        thr, hold, idx = open_base - 0.4 * rng, 10, None
        for i in range(len(f) - hold):
            if f[i] < thr and np.all(f[i : i + hold] < thr + tiny):
                idx = i
                break
        grasps[int(ep)] = idx

    missing = [ep for ep, g in grasps.items() if g is None]
    return grasps, Check(
        "Grasp event detection",
        WARN if missing else PASS,
        f"No clear gripper close in {len(missing)} episode(s)"
        if missing
        else f"A gripper close was detected in all {len(grasps)} episodes (joint '{names[gi]}')",
        details=["An episode with no gripper close is usually a failed or aborted demo. Review these before training."]
        if missing
        else [],
        flagged_episodes=missing,
    )
