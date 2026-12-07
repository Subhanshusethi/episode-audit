"""D. Task coverage: where was the object placed at the start of each episode?

Opt-in (needs the object's colour): pass --object-hsv-lower / --object-hsv-upper.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from episode_audit.checks.camera import extract_global_frames
from episode_audit.core import PASS, SKIP, WARN, Check
from episode_audit.report import pil_to_uri


def _colour_mask(rgb: np.ndarray, lo: tuple, hi: tuple) -> np.ndarray:
    """HSV threshold. Bounds use the OpenCV convention: H 0-179, S/V 0-255."""
    from PIL import Image

    hsv = np.array(Image.fromarray(rgb).convert("HSV")).astype(np.float32)
    h = hsv[..., 0] * 179.0 / 255.0
    return (
        (h >= lo[0])
        & (h <= hi[0])
        & (hsv[..., 1] >= lo[1])
        & (hsv[..., 1] <= hi[1])
        & (hsv[..., 2] >= lo[2])
        & (hsv[..., 2] <= hi[2])
    )


def _blobs(mask: np.ndarray, cell: int = 4, min_px: int = 60, max_px: int = 6000, min_fill: float = 0.25) -> list[dict]:
    """Object-sized connected colour regions (8-connected on a coarse cell grid)."""
    from collections import deque

    H, W = mask.shape
    gh, gw = H // cell, W // cell
    on = mask[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).mean(axis=(1, 3)) >= 0.5
    seen = np.zeros_like(on)
    out = []
    for sy, sx in zip(*np.nonzero(on), strict=True):
        if seen[sy, sx]:
            continue
        comp, q = [], deque([(sy, sx)])
        seen[sy, sx] = True
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < gh and 0 <= nx < gw and on[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
        ys = [c[0] for c in comp]
        xs = [c[1] for c in comp]
        y0, y1, x0, x1 = min(ys) * cell, (max(ys) + 1) * cell, min(xs) * cell, (max(xs) + 1) * cell
        fill = len(comp) / (((y1 - y0) // cell) * ((x1 - x0) // cell))
        sub = mask[y0:y1, x0:x1]
        px = int(sub.sum())
        if min_px <= px <= max_px and fill >= min_fill:
            py, pxx = np.nonzero(sub)
            out.append(
                {
                    "px": px,
                    "cx": float(pxx.mean() + x0),
                    "cy": float(py.mean() + y0),
                    "bbox": (int(x0), int(y0), int(x1), int(y1)),
                }
            )
    return out


def check_coverage(ds: dict, workspace_cam: str, hsv_lo: tuple, hsv_hi: tuple, tmp: Path) -> Check:
    """Where was the object placed at the start of each episode?

    The object sits still from episode start until it is grasped, so the start frame
    shows it unoccluded. A colour blob only counts as the object if its spot no
    longer matches at the end of the same episode (the object was picked up) —
    static background of a similar colour stays put and is ignored. Detections far
    from the main cluster are then dropped as likely misdetections and listed.
    """
    from PIL import Image, ImageDraw

    ep_index, ep_start, ep_len = ds["ep_index"], ds["ep_start"], ds["ep_length"]
    start_idx = {int(e): int(s + min(15, 0.05 * L)) for e, s, L in zip(ep_index, ep_start, ep_len, strict=True)}
    end_idx = {int(e): int(s + 0.95 * L) for e, s, L in zip(ep_index, ep_start, ep_len, strict=True)}
    frames = extract_global_frames(
        ds, workspace_cam, sorted(set(start_idx.values()) | set(end_idx.values())), tmp / "coverage"
    )

    def load(g):
        p = frames.get(g)
        return np.array(Image.open(p).convert("RGB")) if p else None

    found: dict[int, dict] = {}
    missed: list[int] = []
    starts: dict[int, np.ndarray] = {}
    for ep in sorted(start_idx):
        s_img, e_img = load(start_idx[ep]), load(end_idx[ep])
        if s_img is None or e_img is None:
            missed.append(ep)
            continue
        starts[ep] = s_img
        e_mask = _colour_mask(e_img, hsv_lo, hsv_hi)
        cands = [
            b
            for b in _blobs(_colour_mask(s_img, hsv_lo, hsv_hi))
            if e_mask[b["bbox"][1] : b["bbox"][3], b["bbox"][0] : b["bbox"][2]].sum() < 0.35 * b["px"]
        ]
        if cands:
            found[ep] = max(cands, key=lambda b: b["px"])
        else:
            missed.append(ep)

    n = len(start_idx)
    hint = (
        "tune --object-hsv-lower/--object-hsv-upper for your object's colour, or pick a camera with "
        "a clear view of the table via --workspace-camera."
    )
    if len(found) < 0.6 * n:
        return Check(
            "Object placement coverage",
            SKIP,
            f"Object found in only {len(found)}/{n} episodes — too few to measure coverage reliably",
            details=[hint[0].upper() + hint[1:]],
        )

    eps = list(found)
    xy = np.array([(found[e]["cx"], found[e]["cy"]) for e in eps])
    med = np.median(xy, axis=0)
    mad = np.median(np.abs(xy - med), axis=0) * 1.4826 + 1.0
    off = np.any(np.abs(xy - med) > 4 * mad, axis=1)
    kept = xy[~off]
    outliers = [eps[i] for i in np.nonzero(off)[0]]

    H, W = next(iter(starts.values())).shape[:2]
    spread_x = float(np.ptp(kept[:, 0])) / W * 100
    spread_y = float(np.ptp(kept[:, 1])) / H * 100

    bg = Image.fromarray(next(iter(starts.values())))
    d = ImageDraw.Draw(bg)
    for (x, y), bad in zip(xy, off, strict=True):
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(255, 200, 0) if bad else (255, 0, 0), width=2)

    tiles = []
    for ep in eps[:: max(1, len(eps) // 8)][:8]:
        t = Image.fromarray(starts[ep])
        td = ImageDraw.Draw(t)
        x0, y0, x1, y1 = found[ep]["bbox"]
        td.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], outline=(0, 255, 0), width=3)
        td.text((8, 8), f"ep {ep}", fill=(255, 255, 255))
        tiles.append(t.resize((W // 2, H // 2)))
    preview = Image.new("RGB", (W // 2 * 4, H // 2 * ((len(tiles) + 3) // 4)))
    for i, t in enumerate(tiles):
        preview.paste(t, ((i % 4) * (W // 2), (i // 4) * (H // 2)))

    narrow = spread_x < 20 or spread_y < 15
    details = [
        f"Measured at the start of each episode on the '{workspace_cam}' camera.",
        f"Horizontal: {np.ptp(kept[:, 0]):.0f}px of {W}px · Vertical: {np.ptp(kept[:, 1]):.0f}px of {H}px "
        f"({len(kept)} episodes).",
        "First check the detection preview: every green box must sit on the object. If it does not, this "
        "number is meaningless — " + hint,
    ]
    if outliers:
        details.append(
            f"Dropped as off-cluster (likely misdetections, check them in the overlay in yellow): {outliers}"
        )
    if missed:
        details.append(f"Object not found in: {missed}")
    if narrow:
        details.append(
            "Coverage is narrow. A policy only generalises to placements it has actually seen — "
            "to pick across a wider area, record demos spanning that whole area."
        )
    return Check(
        "Object placement coverage",
        WARN if narrow else PASS,
        f"Object placement spans {spread_x:.1f}% of frame width and {spread_y:.1f}% of height",
        details=details,
        images=[
            ("Detection preview — green box should be on the object in every tile", pil_to_uri(preview)),
            ("Object start position in every episode (red = kept, yellow = dropped as off-cluster)", pil_to_uri(bg)),
        ],
    )
