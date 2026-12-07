"""Build small synthetic LeRobot datasets on disk with known, planted problems."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

BIMANUAL = (
    [f"left_joint{i}" for i in range(1, 4)]
    + ["left_gripper"]
    + [f"right_joint{i}" for i in range(1, 4)]
    + ["right_gripper"]
)


def make_episode(rng: np.random.Generator, n: int, dim: int, names: list[str], scale: float = 1.0) -> np.ndarray:
    """Smooth reach-and-return trajectory from a fixed rest pose, plus one gripper close."""
    t = np.linspace(0, 1, n)[:, None]
    amp = rng.uniform(0.4, 0.6, size=(1, dim))
    traj = amp * np.sin(np.pi * t) ** 2
    for i, name in enumerate(names):
        if "gripper" in name:
            traj[:, i] = np.where((t[:, 0] > 0.4) & (t[:, 0] < 0.8), 0.0, 0.05)
    return (traj + rng.normal(0, 1e-4, size=traj.shape)) * scale


def write_dataset(
    root: Path,
    episodes: list[np.ndarray],
    names: list[str],
    fps: int = 30,
    timestamps: list[np.ndarray] | None = None,
    version: str = "v3.0",
    action_lead: int = 3,
) -> Path:
    """Write a LeRobot-layout dataset (no videos). action = state shifted `action_lead` frames ahead."""
    dim = episodes[0].shape[1]
    lengths = [len(e) for e in episodes]
    state = np.concatenate(episodes)
    action = np.concatenate([np.vstack([e[action_lead:], np.repeat(e[-1:], action_lead, 0)]) for e in episodes])
    ep_col = np.concatenate([np.full(n, i) for i, n in enumerate(lengths)])
    fi = np.concatenate([np.arange(n) for n in lengths])
    ts = np.concatenate(timestamps) if timestamps else fi / fps

    info = {
        "codebase_version": version,
        "fps": fps,
        "total_episodes": len(episodes),
        "total_frames": int(sum(lengths)),
        "features": {
            "observation.state": {"dtype": "float32", "shape": [dim], "names": names},
            "action": {"dtype": "float32", "shape": [dim], "names": names},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    if version.startswith("v3"):
        (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
        pq.write_table(
            pa.table({"episode_index": list(range(len(lengths))), "length": lengths}),
            root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
        )
    else:
        (root / "meta" / "episodes.jsonl").write_text(
            "\n".join(json.dumps({"episode_index": i, "length": n}) for i, n in enumerate(lengths))
        )
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "observation.state": state.astype(np.float32).tolist(),
                "action": action.astype(np.float32).tolist(),
                "timestamp": ts.astype(np.float32),
                "frame_index": fi,
                "episode_index": ep_col,
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    return root


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def episodes(rng) -> list[np.ndarray]:
    return [make_episode(rng, int(rng.integers(140, 160)), len(BIMANUAL), BIMANUAL) for _ in range(20)]
