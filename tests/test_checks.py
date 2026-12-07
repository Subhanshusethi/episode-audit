from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import BIMANUAL, make_episode, write_dataset

from episode_audit.checks import structure, trajectory
from episode_audit.checks.camera import find_frozen_runs
from episode_audit.cli import main
from episode_audit.core import FAIL, PASS, SKIP, WARN, arm_of, load_dataset
from episode_audit.metrics import compute_episode_metrics


def audit(root, capsys, *extra) -> tuple[int, dict]:
    with pytest.raises(SystemExit) as exc:
        main(["--dataset", str(root), "--skip-video", "--output-format", "json", "--out", str(root / "r.html"), *extra])
    report = json.loads(capsys.readouterr().out)
    return exc.value.code, report


def status_of(report: dict, name: str) -> dict:
    return next(c for c in report["checks"] if c["name"] == name)


def test_clean_dataset_passes(tmp_path, episodes, capsys):
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL)
    code, report = audit(root, capsys)
    assert code == 0
    assert not [c for c in report["checks"] if c["status"] == FAIL]
    assert report["cleanup"]["delete"] == []
    assert (root / "r.html").read_text().startswith("<!doctype html>")


def test_late_start_is_flagged_for_deletion(tmp_path, episodes, capsys):
    late = 7
    ep = episodes[late]
    episodes[late] = ep[len(ep) // 3 :]  # recording started a third of the way into the reach
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL)
    code, report = audit(root, capsys)
    assert code == 1
    check = status_of(report, "Recording started mid-task")
    assert check["status"] == FAIL and check["flagged_episodes"] == [late]
    assert late in report["cleanup"]["delete"]


def test_timestamp_gap(tmp_path, episodes):
    fps = 30
    ts = [np.arange(len(e)) / fps for e in episodes]
    ts[4][50:] += 0.5  # half a second of dropped frames
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL, fps=fps, timestamps=ts)
    check = structure.check_timing(load_dataset(root))
    assert check.status == FAIL and check.flagged_episodes == [4]


def test_episode_at_wrong_rate(tmp_path, episodes):
    ts = [np.arange(len(e)) / 30 for e in episodes]
    ts[2] = np.arange(len(episodes[2])) / 25  # this episode ran at 25 fps
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL, fps=30, timestamps=ts)
    check = structure.check_timing(load_dataset(root))
    assert check.flagged_episodes == [2]


def test_idle_arm_across_dataset(tmp_path, episodes):
    for e in episodes:
        e[:, :4] = e[0, :4]  # left arm (joints + gripper) never moves
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL)
    check = trajectory.check_arm_activity(load_dataset(root))
    assert check.status == WARN and "left" in check.summary


def test_start_pose_clusters_two_sessions(tmp_path, episodes):
    for e in episodes[10:]:  # second "session" parks right_joint2 ~10° further
        e[:, BIMANUAL.index("right_joint2")] += np.radians(10)
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL)
    check = trajectory.check_start_pose_clusters(load_dataset(root), np.radians(5))
    assert check.status == WARN
    assert check.table[0][0] == "right_joint2"
    assert check.table[0][3].startswith("10: 10–19") or check.table[0][2].startswith("10: 10–19")
    assert check.flagged_episodes == []  # dataset-level, never a deletion reason


def test_single_home_pose_is_one_cluster(tmp_path, episodes):
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL)
    assert trajectory.check_start_pose_clusters(load_dataset(root), np.radians(5)).status == PASS


def test_degree_units_and_so100_names(tmp_path, rng, capsys):
    names = [
        "shoulder_pan.pos",
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "wrist_flex.pos",
        "wrist_roll.pos",
        "gripper.pos",
    ]
    eps = [make_episode(rng, 150, len(names), names, scale=100.0) for _ in range(12)]
    root = write_dataset(tmp_path / "ds", eps, names)
    ds = load_dataset(root)
    assert ds["unit"] == "deg"
    assert {arm_of(n) for n in names} == {"arm"}  # one arm, not one 'arm' per joint prefix
    code, report = audit(root, capsys)
    assert status_of(report, "Joint step plausibility")["status"] == PASS
    assert status_of(report, "Recording started mid-task")["status"] == PASS
    assert code == 0


def test_v21_layout_loads(tmp_path, episodes):
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL, version="v2.1")
    ds = load_dataset(root)
    assert len(ds["ep_index"]) == len(episodes)
    assert ds["state"].shape == (sum(len(e) for e in episodes), len(BIMANUAL))


def test_no_cameras_skips_video_checks(tmp_path, episodes):
    root = write_dataset(tmp_path / "ds", episodes, BIMANUAL)
    assert structure.check_videos(load_dataset(root)).status == SKIP


def test_frozen_run_needs_robot_motion():
    n = 200
    diffs = np.full(n - 1, 2.0)
    idx = np.arange(1, n)
    diffs[49:99] = 0.0  # frames 49..99 identical
    moving = np.linspace(0, 1, n)[:, None].repeat(3, 1)
    still = np.zeros((n, 3))
    runs = find_frozen_runs(diffs, idx, moving, min_len=15, freeze_eps=0.15, min_motion=0.05)
    assert len(runs) == 1 and runs[0][0] == 49 and runs[0][1] == 51
    assert find_frozen_runs(diffs, idx, still, min_len=15, freeze_eps=0.15, min_motion=0.05) == []


def test_metrics_match_reference_formula():
    actions = np.cumsum(np.ones((10, 2)), axis=0)  # constant velocity -> zero jerk
    m = compute_episode_metrics(actions, 0, fps=10)
    assert m["n_frames"] == 10 and m["duration_s"] == 1.0
    assert m["median_jerk"] == 0.0 and m["max_velocity"] == round(float(np.sqrt(2)), 4)
    assert m["final_action"] == [10.0, 10.0]


def test_frozen_camera_end_to_end(tmp_path, episodes):
    cv2 = pytest.importorskip("cv2")
    import shutil

    if not shutil.which("ffprobe"):
        pytest.skip("needs ffprobe")
    from episode_audit.checks.camera import check_cameras

    root = write_dataset(tmp_path / "ds", episodes[:4], BIMANUAL)
    info = json.loads((root / "meta" / "info.json").read_text())
    info["features"]["observation.images.front"] = {"dtype": "video", "shape": [3, 64, 64]}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    vdir = root / "videos" / "observation.images.front" / "chunk-000"
    vdir.mkdir(parents=True)

    n = sum(len(e) for e in episodes[:4])
    frozen_ep, start = 2, sum(len(e) for e in episodes[:2]) + 40  # 30 frozen frames mid-reach in episode 2
    garbled = len(episodes[0]) + 70  # one garbage frame in episode 1
    writer = cv2.VideoWriter(str(vdir / "file-000.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    noise = np.random.default_rng(1)
    for g in range(n):
        src = start if start <= g < start + 30 else g
        img = np.full((64, 64, 3), 40, np.uint8)
        cv2.circle(img, (src % 64, 32), 8, (255, 255, 255), -1)  # moving dot
        if not (start <= g < start + 30):
            img = cv2.add(img, noise.integers(0, 6, img.shape, dtype=np.uint8))  # sensor noise
        if g == garbled:
            img = noise.integers(0, 255, img.shape, dtype=np.uint8)  # one corrupted frame
        writer.write(img)
    writer.release()

    ds = load_dataset(root)
    (corruption, frozen, rate), spikes, _ = check_cameras(
        ds, ["front"], 3.0, freeze_eps=0.15, min_freeze_s=0.5, quiet=True
    )
    assert frozen.status == WARN
    assert frozen.flagged_episodes == [frozen_ep]
    assert corruption.flagged_episodes == [1]
    assert spikes["front"] == {1: [garbled]}
    assert rate.status == PASS  # the long freeze is a dropout, not a low frame rate


def test_stutter_is_rate_not_corruption(tmp_path, episodes):
    """Every 6th frame repeated (camera at ~50 of 60 fps): no corruption, but a low delivered rate."""
    from episode_audit.checks.camera import find_spikes, repeated_fraction_by_episode

    rng = np.random.default_rng(2)
    n = 600
    diffs = rng.normal(5.5, 0.8, n - 1).clip(3)
    idx = np.arange(1, n)
    diffs[::6] = 0.0  # repeated frame
    diffs[1::6] *= 2  # next real frame carries two frames of motion
    skip = diffs + np.roll(diffs, -1)  # steady motion: stepping over a frame adds both jumps
    assert find_spikes(diffs, idx, skip, 3.0) == []
    root = write_dataset(tmp_path / "ds", [episodes[0][:300], episodes[1][:300]], BIMANUAL)
    rep = repeated_fraction_by_episode(load_dataset(root), diffs, idx, 0.15)
    assert all(abs(f - 1 / 6) < 0.02 for f in rep.values())


def test_garbled_frame_is_corruption():
    from episode_audit.checks.camera import find_spikes

    rng = np.random.default_rng(3)
    n = 300
    diffs = rng.normal(5.0, 0.5, n - 1)
    idx = np.arange(1, n)
    skip = diffs + np.roll(diffs, -1)
    k = 120  # frame idx[k] is garbage: big jump in and out, but its neighbours match
    diffs[k], diffs[k + 1], skip[k] = 40.0, 41.0, 6.0
    j = 200  # fast motion: big jumps in and out, and the neighbours differ a lot too
    diffs[j], diffs[j + 1], skip[j] = 30.0, 30.0, 58.0
    assert find_spikes(diffs, idx, skip, 3.0) == [int(idx[k])]
