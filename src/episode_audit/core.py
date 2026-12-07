"""Shared data types and dataset loading.

Reads a LeRobot v3.0 dataset directly from parquet/mp4. `lerobot` itself is never
imported, so this works in any environment with numpy + pyarrow.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"


@dataclass
class Check:
    """Result of one check. `flagged_episodes` feed the cleanup recommendation."""

    name: str
    status: str
    summary: str
    details: list[str] = field(default_factory=list)
    flagged_episodes: list[int] = field(default_factory=list)
    table: list[list[str]] | None = None
    table_header: list[str] | None = None
    images: list[tuple[str, str]] = field(default_factory=list)  # (caption, data-uri)
    svg: str | None = None
    commands: list[tuple[str, str]] = field(default_factory=list)  # (caption, shell command)


def load_dataset(root: Path) -> dict:
    """Load metadata and the low-dimensional columns of a LeRobot v2.1 or v3.0 dataset."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text())

    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    jsonl = root / "meta" / "episodes.jsonl"
    if ep_files:  # v3.0
        ep_d = pa.concat_tables([pq.read_table(f, columns=["episode_index", "length"]) for f in ep_files]).to_pydict()
    elif jsonl.exists():  # v2.x
        rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
        ep_d = {"episode_index": [r["episode_index"] for r in rows], "length": [r["length"] for r in rows]}
    else:
        raise FileNotFoundError(f"No episode metadata in {root / 'meta'} — is this a LeRobot v2.1/v3.0 dataset?")
    order = np.argsort(np.array(ep_d["episode_index"]))
    ep_index = np.array(ep_d["episode_index"])[order]
    ep_length = np.array(ep_d["length"])[order]

    data_files = sorted((root / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files under {root / 'data'}")
    schema = pq.read_schema(data_files[0])
    want = ["observation.state", "action", "episode_index", "frame_index", "timestamp"]
    cols = [c for c in want if c in schema.names]
    data = pa.concat_tables([pq.read_table(f, columns=cols) for f in data_files]).to_pydict()
    # Global frame order must be (episode, frame) so it lines up with the concatenated videos.
    if "episode_index" in data and "frame_index" in data:
        perm = np.lexsort((np.asarray(data["frame_index"]), np.asarray(data["episode_index"])))
        if not np.all(perm[1:] > perm[:-1]):
            data = {k: [v[i] for i in perm] for k, v in data.items()}

    feats = info.get("features", {})
    cameras = [k.replace("observation.images.", "") for k, v in feats.items() if v.get("dtype") == "video"]

    def _names(key: str) -> list[str]:
        n = feats.get(key, {}).get("names", []) or []
        if isinstance(n, dict):  # {"motors": [...]} style
            n = [x for v in n.values() for x in v]
        if n and isinstance(n[0], dict):
            n = [x for g in n for x in g.get("motor_names", [])]
        return list(n)

    def _arr(key: str, dtype) -> np.ndarray | None:
        return np.array(data[key], dtype=dtype) if key in data else None

    state = _arr("observation.state", np.float64)
    action = _arr("action", np.float64)
    dim = (action if action is not None else state).shape[1] if (action is not None or state is not None) else 0
    names = _names("action") or _names("observation.state")
    if len(names) != dim:
        names = [f"joint_{i}" for i in range(dim)]

    # Thresholds are written in radians. Datasets stored in degrees (e.g. SO-100, range ±100)
    # get every angular threshold scaled by 180/pi.
    ref = state if state is not None else action
    unit_scale = 180.0 / np.pi if ref is not None and np.nanmax(np.abs(ref)) > 2 * np.pi + 1 else 1.0

    return {
        "root": root,
        "unit_scale": unit_scale,
        "unit": "deg" if unit_scale != 1.0 else "rad",
        "info": info,
        "fps": float(info.get("fps", 30)),
        "total_episodes": int(info.get("total_episodes", len(ep_index))),
        "total_frames": int(info.get("total_frames", int(ep_length.sum()))),
        "ep_index": ep_index,
        "ep_length": ep_length,
        "ep_start": np.concatenate([[0], np.cumsum(ep_length)[:-1]]).astype(int),
        "cameras": sorted(cameras),
        "joint_names": names,
        "state": state,
        "action": action,
        "episode_index": _arr("episode_index", np.int64),
        "frame_index": _arr("frame_index", np.int64),
        "timestamp": _arr("timestamp", np.float64),
    }


def camera_video_files(root: Path, cam: str) -> list[Path]:
    """Video files of one camera in global frame order (v3.0 and v2.x layouts)."""
    key = f"observation.images.{cam}"
    files = sorted((root / "videos" / key).rglob("*.mp4"))  # v3.0: videos/<key>/chunk-*/file-*.mp4
    if not files:  # v2.x: videos/chunk-*/<key>/episode_*.mp4
        files = sorted((root / "videos").glob(f"*/{key}/*.mp4"))
    return files


def video_segments(ds: dict, cam: str) -> list[tuple[Path, int | None, int | None]]:
    """(file, first global frame, frames to use) for each video file of a camera.

    v3.0 stores many episodes per file, concatenated in order: start/limit are None and the
    caller keeps counting. v2.x stores one file per episode (episode_000123.mp4); those files
    often hold a frame more than the episode, so each is pinned to its episode's start and
    length to keep global frame numbers aligned with the parquet rows.
    """
    pos = {int(e): i for i, e in enumerate(ds["ep_index"])}
    out: list[tuple[Path, int | None, int | None]] = []
    for f in camera_video_files(ds["root"], cam):
        m = re.fullmatch(r"episode_(\d+)", f.stem)
        if m and int(m.group(1)) in pos:
            i = pos[int(m.group(1))]
            out.append((f, int(ds["ep_start"][i]), int(ds["ep_length"][i])))
        else:
            out.append((f, None, None))
    return out


def _ffprobe(path: Path, entries: str) -> str:
    return subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def video_frame_count(path: Path) -> int:
    try:
        return int(_ffprobe(path, "stream=nb_frames"))
    except Exception:
        return -1


def video_fps(path: Path) -> float | None:
    """Average frame rate of the first video stream, or None if ffprobe is unavailable."""
    try:
        num, _, den = _ffprobe(path, "stream=avg_frame_rate").partition("/")
        return float(num) / float(den or 1)
    except Exception:
        return None


ARM_PREFIXES = {"left", "right", "l", "r", "arm0", "arm1", "arm2", "arm3"}


def arm_of(joint: str) -> str:
    """'left_joint3' -> 'left'. Joints without a left/right prefix belong to a single 'arm'."""
    prefix = joint.replace(".", "_").split("_")[0].lower()
    return prefix if prefix in ARM_PREFIXES else "arm"


def gripper_indices(names: list[str]) -> list[int]:
    return [i for i, n in enumerate(names) if "finger" in n or "gripper" in n]


def format_ranges(eps: list[int]) -> str:
    """[0,1,2,5,7,8] -> '0–2, 5, 7–8'."""
    out, eps = [], sorted(eps)
    i = 0
    while i < len(eps):
        j = i
        while j + 1 < len(eps) and eps[j + 1] == eps[j] + 1:
            j += 1
        out.append(str(eps[i]) if i == j else f"{eps[i]}–{eps[j]}")
        i = j + 1
    return ", ".join(out)
