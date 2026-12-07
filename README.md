# episode-audit

**Find the bad episodes in a LeRobot dataset before you train on them.**

`episode-audit` reads a LeRobot dataset (v3.0 or v2.1, local or from the Hub), runs about 20 checks on the
joint data and the videos, and gives you:

- a **self-contained HTML report** that explains every finding in plain language,
- a **ranked list of episodes to delete or review**, merged across all checks,
- the **exact `lerobot-edit-dataset` command** to remove them,
- an exit code of 1 on any hard failure, so it can gate a training pipeline in CI.

It doesn't import `lerobot`: numpy and pyarrow are enough for the joint checks, and OpenCV + ffmpeg add the
video checks.

![report screenshot](https://raw.githubusercontent.com/Subhanshusethi/episode-audit/main/docs/report.png)

## Why

When a policy trained on teleoperated demos underperforms while its training loss looks fine, the cause is
often the data, not the model. Problems like these are common and easy to miss:

- recordings that **started late**, with the arm already mid-reach or holding the object at frame 0,
- one **slow recording** that makes a converter resample the **whole dataset** to a lower fps,
- an arm that is **idle in every episode** but still fills action dimensions and dominates the normalised loss,
- **recording sessions with different home poses**, which a policy can learn as a shortcut,
- a camera that **delivers fewer frames per second** than the dataset declares, with the gaps silently filled
  with repeated frames,
- teleop dropouts and grippers that never close.

Generic smoothness metrics don't catch these: a late-start episode can have perfectly normal jerk. The checks
here target these failure modes directly, and on real teleop datasets they flagged the same episodes a manual
review had found, in seconds.

## Install

```bash
pip install "episode-audit[video]"
# needs ffmpeg/ffprobe on PATH for the video checks
```

Extras: `video` (OpenCV + Pillow; corruption, frozen-camera and coverage checks), `hub` (download by `--repo-id`).

## Use

```bash
episode-audit --dataset path/to/my_dataset                  # full audit, writes my_dataset_audit.html
episode-audit --dataset path/to/my_dataset --skip-video     # seconds instead of minutes
episode-audit --repo-id lerobot/svla_so100_pickplace        # from the HF cache / Hub
episode-audit --dataset path/to/my_dataset --output-format json > audit.json
```

Terminal output (abridged):

```
  [PASS] Timestamp consistency: Timestamps advance by 1/30 s in every episode
  [PASS] Per-camera video frames & fps: All 3 cameras contain 24000 frames at 30 fps
  [FAIL] Recording started mid-task: 3 episode(s) start with the arm already partway through the task
  [PASS] Start pose clusters: The rest pose forms a single group
  [WARN] Episode quality outliers (IQR): 2 of 40 episodes are an outlier on at least one metric

    ep | action | reasons
     7 | delete | Grasp event detection, Recording started mid-task
    15 | delete | Recording started mid-task
   ...
  Recommended to delete : [7, 15, 22, 31]

lerobot-edit-dataset --repo_id local/my_dataset --root ... \
    --operation.type delete_episodes --operation.episode_indices "[7, 15, 22, 31]"
```

## What it checks

| Area | Check | Catches |
|---|---|---|
| Structure | NaN/Inf, frame ordering | broken conversions |
| | **Timestamp consistency** | dropped frames, episodes at a different fps than declared |
| | **Video frames & fps** | missing/short videos; cameras encoded at the wrong rate (e.g. a whole dataset resampled because of one slow recording) |
| | Raw recording coverage (`--raw-dir`) | recordings that silently produced no episode |
| Joints | Joint step plausibility | encoder wraparound, unit errors, dropped frames |
| | Action vs. state separation | labels that are a copy of the state ("stay where you are") |
| | **Per-arm activity** | an arm that stopped being recorded mid-dataset, or is idle across the whole dataset |
| | **Recording started mid-task** | late recording starts (hard failure) |
| | **Start pose clusters** | two sessions with different home poses, which the policy can learn as a shortcut |
| | Grasp event detection | demos where the gripper never closes |
| Metrics | Episode quality outliers (IQR) | unusual length, jerk, jerk spikes, peak velocity, idle time, end pose |
| Cameras | Image corruption scan | torn / garbled frames |
| | **Frozen camera stream** | the image stops changing while the joints keep moving (camera dropout) |
| | **Camera delivered frame rate** | a camera that silently runs slower than the dataset fps, with the gaps filled by repeated frames |
| | Filmstrips | everything else: a person in frame, a bumped camera, a failed demo |
| Coverage | Object placement (opt-in, by colour) | demos that only cover a small part of the workspace |

Angles are in radians by default. Datasets stored in degrees (SO-100/101 style) are detected and every angular
threshold is scaled automatically. Each threshold has a flag; see `episode-audit --help`.

An episode is **recommended for deletion** when it fails a hard check (frame ordering, timestamps, joint
jump, action ≈ state, mid-task start) or has at least `--min-flags-to-delete` (default 2) independent reasons.
Everything else is listed for review. Look at flagged episodes in `lerobot-dataset-viz` before deleting.

## Related tools

Other people are working on LeRobot dataset quality too, and their tools are worth a look:
[robovet](https://pypi.org/project/robovet/), [lerobot-doctor](https://pypi.org/project/lerobot-doctor/),
[Calibra](https://discuss.huggingface.co/t/calibra-v0-7-1-dataset-integrity-for-robot-learning/178376),
[score_lerobot_episodes](https://github.com/RoboticsData/score_lerobot_episodes),
[democlean](https://pypi.org/project/democlean/). `episode-audit` focuses on teleoperation failure modes
(late starts, idle arms, session shortcuts, camera dropouts, fps resampling) and turns
everything into a single delete/review list with a ready-to-run cleanup command.

## Credits

The per-episode metrics (`compute_episode_metrics`, `detect_outliers` in `metrics.py`) are ported unchanged
from `lerobot-dataset-quality` by Stefano Maestri, proposed to LeRobot in
[huggingface/lerobot#3762](https://github.com/huggingface/lerobot/pull/3762) (Apache-2.0), so the numbers
match that tool. See [NOTICE](https://github.com/Subhanshusethi/episode-audit/blob/main/NOTICE).

## Development

```bash
uv venv && uv pip install -e '.[dev]'
pytest -q && ruff check . && ruff format --check .
```

The tests build small synthetic datasets with planted problems (late start, timestamp gap, idle arm, two
home poses, degree units, v2.1 layout, a frozen camera in a real mp4) and assert that each is caught.

## License

Apache-2.0
