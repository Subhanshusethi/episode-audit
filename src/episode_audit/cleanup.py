"""F. Cleanup recommendation: which episodes to drop, with ready-to-run lerobot commands."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from episode_audit.core import FAIL, PASS, WARN, Check

# Checks whose per-episode flags mean the episode itself is broken (not just unusual).
HARD_CHECKS = {
    "Frame ordering",
    "Timestamp consistency",
    "Joint step plausibility",
    "Action vs. state separation",
    "Recording started mid-task",
}


def collect_episode_reasons(sections: list[tuple[str, list[Check]]], quality: dict | None) -> dict[int, dict]:
    """Merge every per-episode flag into {episode: {"reasons": set, "hard": bool}}.

    Length is measured by both tools; it is folded into a single "duration" reason so a
    long episode is not counted twice.
    """
    out: dict[int, dict] = defaultdict(lambda: {"reasons": set(), "hard": False})
    for _, checks in sections:
        for c in checks:
            if c.status not in (FAIL, WARN) or c.name == "Episode quality outliers (IQR)":
                continue
            reason = "duration" if c.name == "Episode duration outliers" else c.name
            for ep in c.flagged_episodes:
                out[ep]["reasons"].add(reason)
                if c.name in HARD_CHECKS:
                    out[ep]["hard"] = True
    if quality:
        for ep, flags in quality["outliers"].items():
            for f in flags:
                out[ep]["reasons"].add("duration" if f.startswith("duration_") else f"quality:{f}")
    return dict(out)


def recommend_cleanup(reasons: dict[int, dict], min_flags: int) -> tuple[list[int], list[int]]:
    """(delete, review): delete = hard failure or >= min_flags independent reasons."""
    delete = sorted(ep for ep, r in reasons.items() if r["hard"] or len(r["reasons"]) >= min_flags)
    review = sorted(ep for ep in reasons if ep not in delete)
    return delete, review


def build_commands(
    root: Path, repo_id: str, delete: list[int], review: list[int], lerobot_project: str | None
) -> list[tuple[str, str]]:
    """Copy-pasteable uv commands: inspect in the viewer, then delete into a sibling folder."""
    uv = f"uv run --project {lerobot_project} " if lerobot_project else ""
    root = root.resolve()
    new_root = root.with_name(root.name + "_clean")
    new_repo = repo_id + "_clean"
    cmds: list[tuple[str, str]] = []
    inspect = (delete + review)[:1]
    if inspect:
        cmds.append(
            (
                "Inspect a flagged episode (change --episode-index to view the others listed above)",
                f"{uv}lerobot-dataset-viz \\\n"
                f"    --repo-id {repo_id} \\\n"
                f"    --root {root} \\\n"
                f"    --episode-index {inspect[0]}",
            )
        )

    def delete_cmd(eps: list[int]) -> str:
        return (
            f"{uv}lerobot-edit-dataset \\\n"
            f"    --repo_id {repo_id} \\\n"
            f"    --root {root} \\\n"
            f"    --new_repo_id {new_repo} \\\n"
            f"    --new_root {new_root} \\\n"
            f"    --operation.type delete_episodes \\\n"
            f'    --operation.episode_indices "{eps}"'
        )

    if delete:
        cmds.append((f"Recommended: delete {len(delete)} episode(s) → {new_root}", delete_cmd(delete)))
    if review:
        cmds.append(
            (f"Aggressive: also delete the {len(review)} review-only episode(s)", delete_cmd(sorted(delete + review)))
        )
    if delete or review:
        cmds.append(("Then re-run this check on the cleaned copy", f"episode-audit --dataset {new_root}"))
    return cmds


def check_cleanup(
    reasons: dict[int, dict], delete: list[int], review: list[int], cmds: list[tuple[str, str]], top_bad: int
) -> Check:
    ranked = sorted(reasons.items(), key=lambda x: (not x[1]["hard"], -len(x[1]["reasons"]), x[0]))
    rows = [
        [str(ep), "delete" if ep in delete else "review", str(len(r["reasons"])), ", ".join(sorted(r["reasons"]))]
        for ep, r in ranked[: max(top_bad, len(delete))]
    ]
    details = [
        "Every per-episode flag from the checks above is merged here. An episode is recommended for "
        "deletion when it fails a hard check (frame ordering, timestamps, joint jump, action ≈ state, mid-task start) or has "
        "at least the --min-flags-to-delete number of independent reasons. Review the rest in "
        "lerobot-dataset-viz before deciding.",
        "lerobot-edit-dataset re-indexes the remaining episodes (0…N-1) in the new copy, so episode "
        "numbers in this report only apply to the ORIGINAL dataset.",
    ]
    if delete:
        details.append(f"Delete: {delete}")
    if review:
        details.append(f"Review: {review}")
    return Check(
        "Episodes to remove",
        WARN if delete else PASS,
        f"{len(delete)} episode(s) recommended for deletion, {len(review)} more to review"
        if reasons
        else "No episode was flagged by any check — nothing to remove",
        details=details,
        table=rows or None,
        table_header=["episode", "action", "#reasons", "reasons"],
        commands=cmds,
    )
