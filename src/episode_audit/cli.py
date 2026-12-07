"""episode-audit — find the bad episodes in a LeRobot v3.0 dataset before you train on them.

Writes a self-contained HTML report, prints a terminal summary, and suggests the exact
`lerobot-edit-dataset` command to drop the episodes it flags.

Examples:
    episode-audit --dataset path/to/my_dataset
    episode-audit --dataset path/to/my_dataset --skip-video          # fast: no video decode
    episode-audit --repo-id user/my_dataset                          # from the HF cache / hub
    episode-audit --dataset path/to/my_dataset --output-format json > audit.json

Exit code: 1 if any check FAILs (useful as a CI gate), 0 otherwise.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from episode_audit import __version__
from episode_audit.checks import structure, trajectory
from episode_audit.cleanup import build_commands, check_cleanup, collect_episode_reasons, recommend_cleanup
from episode_audit.core import FAIL, SKIP, Check, load_dataset
from episode_audit.metrics import check_episode_quality, evaluate_episode_quality
from episode_audit.report import render_html

VIDEO_CHECKS = ("Image corruption scan", "Frozen camera stream", "Camera delivered frame rate")


def resolve_dataset(dataset: str | None, repo_id: str | None) -> Path:
    """Local folder if given, else $HF_LEROBOT_HOME/<repo_id>, downloading from the hub if missing."""
    if dataset:
        return Path(dataset)
    if not repo_id:
        sys.exit("[ERROR] Pass --dataset <folder> or --repo-id <user/name>")
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    root = Path(os.environ.get("HF_LEROBOT_HOME", hf_home / "lerobot")) / repo_id
    if not (root / "meta" / "info.json").exists():
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            sys.exit("[ERROR] Downloading from the hub needs: pip install 'episode-audit[hub]'")
        print(f"Downloading {repo_id} → {root}…")
        snapshot_download(repo_id, repo_type="dataset", local_dir=root)
    return root


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="episode-audit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--version", action="version", version=f"episode-audit {__version__}")
    src = ap.add_argument_group("dataset")
    src.add_argument("--dataset", default=None, help="Path to a LeRobot v3.0 dataset root")
    src.add_argument(
        "--repo-id",
        default=None,
        help="Dataset repo id. Without --dataset, loads $HF_LEROBOT_HOME/<repo-id> (downloaded from the hub if "
        "missing). Also used in the printed lerobot commands (default: local/<folder name>)",
    )
    src.add_argument(
        "--raw-dir",
        default=None,
        help="Folder of raw recordings the dataset was converted from — checks none were silently dropped",
    )
    src.add_argument("--raw-glob", default="*.mcap", help="Pattern for raw recordings under --raw-dir")

    out = ap.add_argument_group("output")
    out.add_argument("--out", default=None, help="HTML report path (default: ./<dataset name>_audit.html)")
    out.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="table: terminal summary (default). json: machine-readable report on stdout, progress on stderr",
    )
    out.add_argument("--top-bad", type=int, default=10, help="How many of the worst episodes to list")
    out.add_argument(
        "--lerobot-project",
        default=None,
        help="Prefix printed lerobot commands with `uv run --project <dir>` (for a separate lerobot checkout)",
    )
    out.add_argument("--quiet", action="store_true")

    vid = ap.add_argument_group("video")
    vid.add_argument("--skip-video", action="store_true", help="Skip the full video decode (much faster)")
    vid.add_argument("--cameras", default=None, help="Comma-separated subset of cameras to scan")
    vid.add_argument("--spike-threshold", type=float, default=3.0, help="MADs above median for a corrupt frame")
    vid.add_argument(
        "--freeze-eps", type=float, default=0.15, help="Mean pixel change (0-255) below which a frame is 'unchanged'"
    )
    vid.add_argument("--min-freeze-s", type=float, default=0.5, help="Shortest frozen stretch to report, seconds")

    th = ap.add_argument_group("thresholds (angles in radians; scaled automatically for datasets in degrees)")
    th.add_argument("--max-joint-step", type=float, default=0.5, help="Max plausible per-frame joint change")
    th.add_argument("--min-action-lead", type=float, default=0.002, help="Min mean |action-state| per episode")
    th.add_argument(
        "--min-arm-activity-ratio", type=float, default=0.2, help="Arm idle if it moves < this × the busiest arm"
    )
    th.add_argument("--max-start-pose-dev", type=float, default=20.0, help="Start-pose deviation to flag, degrees")
    th.add_argument(
        "--min-cluster-sep", type=float, default=5.0, help="Separation between start-pose groups to flag, degrees"
    )
    th.add_argument("--k-iqr", type=float, default=1.5, help="IQR multiplier for metric outliers (lower = stricter)")
    th.add_argument(
        "--min-flags-to-delete",
        type=int,
        default=2,
        help="Recommend deleting an episode with this many independent reasons (hard failures always)",
    )

    cov = ap.add_argument_group("object placement coverage (opt-in)")
    cov.add_argument("--object-hsv-lower", default=None, help="Object colour lower HSV bound, e.g. 17,60,230")
    cov.add_argument("--object-hsv-upper", default=None, help="Object colour upper HSV bound, e.g. 35,255,255")
    cov.add_argument("--workspace-camera", default=None, help="Static camera for coverage (default: first non-wrist)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    as_json = args.output_format == "json"
    with contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext():
        result = run(args)
    if as_json:
        print(json.dumps(result["json"], indent=2))
    sys.exit(1 if result["failed"] else 0)


def _video_checks(ds: dict, args: argparse.Namespace, tmp: Path) -> tuple[list[Check], list[tuple[str, str]]]:
    from episode_audit.checks.camera import THUMB_FRACTIONS, check_cameras, extract_global_frames
    from episode_audit.report import bgr_to_uri

    try:
        import cv2
    except ImportError:
        msg = "Needs OpenCV: pip install 'episode-audit[video]'"
        return [Check(n, SKIP, msg) for n in VIDEO_CHECKS], []

    cameras = args.cameras.split(",") if args.cameras else ds["cameras"]
    print("Scanning video (decodes every frame — a few minutes for a large dataset)…")
    (corruption, frozen, rate), spikes_by_cam, thumbs_by_cam = check_cameras(
        ds, cameras, args.spike_threshold, args.freeze_eps, args.min_freeze_s, args.quiet
    )

    # Show a sample of flagged frames so they can be confirmed by eye (one decode per camera).
    sample = [(cam, ep, gfs[0]) for cam, by_ep in spikes_by_cam.items() for ep, gfs in sorted(by_ep.items())]
    by_cam: dict[str, list[tuple[int, int]]] = {}
    for cam, ep, gf in sample[:12]:
        by_cam.setdefault(cam, []).append((ep, gf))
    for cam, entries in by_cam.items():
        got = extract_global_frames(ds, cam, [gf for _, gf in entries], tmp / "flagged")
        for ep, gf in entries:
            img = cv2.imread(str(got[gf])) if gf in got else None
            if img is not None:
                corruption.images.append((f"{cam} — episode {ep}, frame {gf} (flagged)", bgr_to_uri(img)))
    if len(sample) > 12:
        corruption.details.append(f"Showing 12 of {len(sample)} flagged locations.")

    filmstrips = []
    main_cam = cameras[0]
    thumbs = thumbs_by_cam.get(main_cam, {})
    for i, ep in enumerate(ds["ep_index"]):
        s, L = int(ds["ep_start"][i]), int(ds["ep_length"][i])
        imgs = [thumbs[j] for j in (int(s + L * f) for f in THUMB_FRACTIONS) if j in thumbs]
        if len(imgs) >= 3:
            filmstrips.append((f"episode {int(ep)} ({main_cam})", bgr_to_uri(np.hstack(imgs), 65)))
    return [corruption, frozen, rate], filmstrips


def run(args: argparse.Namespace) -> dict:
    root = resolve_dataset(args.dataset, args.repo_id)
    if not (root / "meta" / "info.json").exists():
        sys.exit(f"[ERROR] Not a LeRobot dataset (no meta/info.json): {root}")
    repo_id = args.repo_id or f"local/{root.resolve().name}"

    print(f"Loading {root}…")
    ds = load_dataset(root)

    structural = [
        structure.check_summary(ds),
        structure.check_numeric(ds),
        structure.check_frame_ordering(ds),
        structure.check_timing(ds),
        structure.check_duration(ds),
    ]
    if args.raw_dir:
        structural.append(structure.check_raw_coverage(ds, Path(args.raw_dir), args.raw_glob))
    structural.append(structure.check_videos(ds))

    joints = [
        trajectory.check_joint_steps(ds, args.max_joint_step),
        trajectory.check_action_lead(ds, args.min_action_lead),
        trajectory.check_arm_activity(ds, args.min_arm_activity_ratio),
        *trajectory.check_start_pose(ds, np.radians(args.max_start_pose_dev)),
        trajectory.check_start_pose_clusters(ds, np.radians(args.min_cluster_sep)),
        trajectory.detect_grasps(ds)[1],
    ]

    quality = evaluate_episode_quality(ds, args.k_iqr)
    quality_checks = [check_episode_quality(quality, args.k_iqr, args.top_bad)]

    with tempfile.TemporaryDirectory(prefix="episode-audit-") as tmp_s:
        tmp = Path(tmp_s)
        if args.skip_video or not ds["cameras"]:
            reason = "Skipped (--skip-video)" if args.skip_video else "Dataset has no cameras"
            cam_checks = [Check(n, SKIP, reason) for n in VIDEO_CHECKS]
            filmstrips: list[tuple[str, str]] = []
        else:
            cam_checks, filmstrips = _video_checks(ds, args, tmp)

        if args.object_hsv_lower and args.object_hsv_upper and ds["cameras"]:
            from episode_audit.checks.coverage import check_coverage

            ws_cam = args.workspace_camera or next((c for c in ds["cameras"] if "wrist" not in c), ds["cameras"][0])
            print(f"Measuring placement coverage on '{ws_cam}'…")
            coverage = check_coverage(
                ds,
                ws_cam,
                tuple(int(x) for x in args.object_hsv_lower.split(",")),
                tuple(int(x) for x in args.object_hsv_upper.split(",")),
                tmp,
            )
        else:
            coverage = Check(
                "Object placement coverage",
                SKIP,
                "Opt-in: pass --object-hsv-lower/--object-hsv-upper with your object's colour",
            )

    sections = [
        ("Structural integrity", structural),
        ("Joints & trajectory", joints),
        ("Episode quality metrics", quality_checks),
        ("Camera integrity", cam_checks),
        ("Task coverage", [coverage]),
    ]
    reasons = collect_episode_reasons(sections, quality)
    delete, review = recommend_cleanup(reasons, args.min_flags_to_delete)
    cmds = build_commands(root, repo_id, delete, review, args.lerobot_project)
    sections.append(("Cleanup recommendation", [check_cleanup(reasons, delete, review, cmds, args.top_bad)]))

    out = Path(args.out) if args.out else Path(f"{root.resolve().name}_audit.html")
    render_html(ds, sections, filmstrips, out)
    _print_summary(sections, quality, reasons, delete, review, cmds, args.top_bad)
    print(f"\nReport: {out.resolve()}")

    return {
        "failed": any(c.status == FAIL for _, cs in sections for c in cs),
        "json": {
            "episode_audit_version": __version__,
            "dataset": str(root.resolve()),
            "repo_id": repo_id,
            "checks": [
                {
                    "section": title,
                    "name": c.name,
                    "status": c.status,
                    "summary": c.summary,
                    "details": c.details,
                    "flagged_episodes": c.flagged_episodes,
                }
                for title, cs in sections
                for c in cs
            ],
            # same shape as lerobot-dataset-quality --output-format=json
            "metrics": quality["metrics"] if quality else [],
            "outliers": quality["outliers"] if quality else {},
            "cleanup": {
                "delete": delete,
                "review": review,
                "reasons": {ep: sorted(r["reasons"]) for ep, r in reasons.items()},
                "commands": [cmd for _, cmd in cmds],
            },
            "report": str(out.resolve()),
        },
    }


def _print_summary(sections, quality, reasons, delete, review, cmds, top_bad: int) -> None:
    print("\n" + "=" * 70)
    for _, checks in sections:
        for c in checks:
            print(f"  [{c.status:4s}] {c.name}: {c.summary}")
    print("=" * 70)

    if quality:
        metrics = quality["metrics"]

        def agg(key: str, fmt: str, scale: float = 1.0) -> str:
            v = np.array([m[key] for m in metrics], dtype=np.float64) * scale
            return f"{v.mean():{fmt}} ± {v.std():{fmt}} ({v.min():{fmt}}–{v.max():{fmt}})"

        print(f"\nEpisode metrics ({len(metrics)} episodes, mean ± std, min–max):")
        print(f"  Duration         : {agg('duration_s', '.1f')} s")
        print(f"  Median jerk      : {agg('median_jerk', '.4f')}")
        print(f"  Max velocity     : {agg('max_velocity', '.3f')}")
        print(f"  Static fraction  : {agg('static_fraction', '.1f', 100)} %")

    if not reasons:
        print("\nNo episode was flagged by any check — nothing to remove.")
        return
    ranked = sorted(reasons.items(), key=lambda x: (not x[1]["hard"], -len(x[1]["reasons"]), x[0]))
    print(f"\nFlagged episodes ({len(reasons)}), merged across all checks:")
    print(f"  {'ep':>4} | {'action':>6} | reasons")
    print(f"  {'-' * 4} | {'-' * 6} | {'-' * 60}")
    for ep, r in ranked[: max(top_bad, len(delete))]:
        print(f"  {ep:>4} | {'delete' if ep in delete else 'review':>6} | {', '.join(sorted(r['reasons']))}")
    print(f"\n  Recommended to delete : {delete}")
    print(f"  Review first          : {review}")
    print("  (episode numbers refer to THIS dataset — the cleaned copy is re-indexed 0…N-1)")
    for caption, cmd in cmds:
        print(f"\n# {caption}\n{cmd}")
