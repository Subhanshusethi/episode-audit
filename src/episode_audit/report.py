"""Self-contained HTML report (images embedded as data URIs) and small SVG bar charts."""

from __future__ import annotations

import base64
import html as html_lib
import io
from datetime import datetime
from pathlib import Path

from episode_audit import __version__
from episode_audit.core import FAIL, PASS, WARN, Check


def pil_to_uri(img, quality: int = 75) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def bgr_to_uri(img_bgr, quality: int = 72) -> str:
    import cv2

    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def svg_bars(
    values: list[float], labels: list[int], flagged: set[int], title: str, width: int = 900, height: int = 130
) -> str:
    if not values:
        return ""
    vmax = max(values) or 1.0
    n = len(values)
    bw = max(1.0, width / n - 1)
    bars = []
    for i, v in enumerate(values):
        h = (v / vmax) * (height - 26)
        x = i * (width / n)
        color = "var(--bad)" if labels[i] in flagged else "var(--accent)"
        bars.append(
            f'<rect x="{x:.1f}" y="{height - 16 - h:.1f}" width="{bw:.1f}" height="{h:.1f}" '
            f'fill="{color}"><title>ep {labels[i]}: {v:.4f}</title></rect>'
        )
    ticks = []
    for i in range(0, n, max(1, n // 12)):
        ticks.append(f'<text x="{i * (width / n):.1f}" y="{height - 4}" class="tick">{labels[i]}</text>')
    return (
        f'<div class="chart-title">{title}</div>'
        f'<svg viewBox="0 0 {width} {height}" class="chart">{"".join(bars)}{"".join(ticks)}</svg>'
    )


def status_badge(s: str) -> str:
    return f'<span class="badge {s.lower()}">{s}</span>'


def render_html(
    ds: dict, sections: list[tuple[str, list[Check]]], filmstrips: list[tuple[str, str]], out: Path
) -> None:
    n_fail = sum(1 for _, cs in sections for c in cs if c.status == FAIL)
    n_warn = sum(1 for _, cs in sections for c in cs if c.status == WARN)
    n_pass = sum(1 for _, cs in sections for c in cs if c.status == PASS)
    overall = "NOT READY" if n_fail else ("REVIEW NEEDED" if n_warn else "LOOKS GOOD")
    overall_cls = "fail" if n_fail else ("warn" if n_warn else "pass")

    order = {FAIL: 0, WARN: 1}
    issues = sorted(
        (c for _, cs in sections for c in cs if c.status in order and c.name != "Episodes to remove"),
        key=lambda c: order[c.status],
    )
    cleanup = next((c for _, cs in sections for c in cs if c.name == "Episodes to remove"), None)
    glance = "".join(
        f"<li>{status_badge(c.status)} <strong>{html_lib.escape(c.name)}</strong> — {html_lib.escape(c.summary)}</li>"
        for c in issues
    )
    if cleanup is not None:
        glance += f"<li><strong>Cleanup:</strong> {html_lib.escape(cleanup.summary)}</li>"
    glance_html = f'<div class="check glance"><ul>{glance}</ul></div>' if glance else ""

    body = []
    for title, checks in sections:
        body.append(f"<h2>{title}</h2>")
        for c in checks:
            body.append('<div class="check">')
            body.append(
                f'<div class="check-head">{status_badge(c.status)}<span class="check-name">{c.name}</span></div>'
            )
            body.append(f'<p class="check-summary">{c.summary}</p>')
            for d in c.details:
                body.append(f'<p class="detail">{d}</p>')
            if c.flagged_episodes:
                eps = ", ".join(map(str, c.flagged_episodes))
                body.append(f'<p class="detail"><strong>Episodes:</strong> <code>{eps}</code></p>')
            if c.svg:
                body.append(c.svg)
            if c.table and c.table_header:
                body.append(
                    "<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in c.table_header) + "</tr></thead><tbody>"
                )
                for row in c.table:
                    cls = ' class="row-bad"' if any("MISMATCH" in str(x) for x in row) else ""
                    body.append(f"<tr{cls}>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>")
                body.append("</tbody></table>")
            for caption, cmd in c.commands:
                body.append(
                    f'<p class="detail"><strong>{html_lib.escape(caption)}</strong></p>'
                    f"<pre>{html_lib.escape(cmd)}</pre>"
                )
            for caption, uri in c.images:
                body.append(f'<figure><img src="{uri}" alt="{caption}"><figcaption>{caption}</figcaption></figure>')
            body.append("</div>")

    if filmstrips:
        body.append("<h2>Per-episode filmstrips</h2>")
        body.append(
            '<p class="detail">Six evenly spaced frames from each episode. Scan these for '
            "anything the automated checks cannot see: wrong object, occlusions, a person in "
            "frame, a bumped camera, or a demo that visibly failed.</p>"
        )
        for caption, uri in filmstrips:
            body.append(
                f'<div class="strip"><div class="strip-label">{caption}</div><img src="{uri}" alt="{caption}"></div>'
            )

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>episode-audit — {ds["root"].name}</title>
<style>
:root {{ color-scheme: light dark;
  --bg:#f7f7f5; --surface:#fff; --ink:#111; --ink2:#555; --line:#e2e1db;
  --accent:#2a78d6; --good:#0ca30c; --warnc:#eda100; --bad:#d03b3b; }}
@media (prefers-color-scheme: dark) {{ :root {{
  --bg:#111; --surface:#1a1a19; --ink:#f2f2f2; --ink2:#b3b3ad; --line:#2c2c2a;
  --accent:#3987e5; --good:#0ca30c; --warnc:#c98500; --bad:#e66767; }} }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }}
.wrap {{ max-width:1000px; margin:0 auto; padding:28px 18px 60px; }}
h1 {{ font-size:22px; margin:0 0 4px }}
h2 {{ font-size:16px; margin:34px 0 12px; padding-bottom:6px; border-bottom:1px solid var(--line) }}
.sub {{ color:var(--ink2); margin:0 0 18px }}
.verdict {{ padding:14px 16px; border-radius:10px; margin:18px 0 8px; font-weight:600;
  border:1px solid var(--line); background:var(--surface) }}
.verdict.pass {{ border-left:4px solid var(--good) }}
.verdict.warn {{ border-left:4px solid var(--warnc) }}
.verdict.fail {{ border-left:4px solid var(--bad) }}
.check {{ background:var(--surface); border:1px solid var(--line); border-radius:10px;
  padding:14px 16px; margin-bottom:12px }}
.check-head {{ display:flex; align-items:center; gap:9px; margin-bottom:5px }}
.check-name {{ font-weight:600 }}
.check-summary {{ margin:0 0 6px }}
.detail {{ color:var(--ink2); margin:5px 0; font-size:13px }}
.badge {{ font-size:11px; font-weight:700; padding:2px 7px; border-radius:20px; color:#fff }}
.badge.pass {{ background:var(--good) }} .badge.warn {{ background:var(--warnc) }}
.badge.fail {{ background:var(--bad) }} .badge.skip {{ background:#8a8a85 }}
table {{ border-collapse:collapse; width:100%; margin:10px 0; font-size:13px }}
th,td {{ text-align:left; padding:6px 9px; border-bottom:1px solid var(--line) }}
th {{ color:var(--ink2); font-weight:600 }}
.row-bad td {{ color:var(--bad) }}
code {{ background:rgba(128,128,128,.14); padding:1px 5px; border-radius:4px; font-size:12px }}
figure {{ margin:12px 0 }} figure img {{ max-width:100%; border-radius:8px; border:1px solid var(--line) }}
figcaption {{ color:var(--ink2); font-size:12px; margin-top:6px }}
.chart {{ width:100%; height:auto; display:block; margin:6px 0 2px }}
.chart-title {{ font-size:12px; color:var(--ink2); margin-top:10px }}
.tick {{ font-size:8px; fill:var(--ink2) }}
.strip {{ margin:10px 0 }} .strip img {{ max-width:100%; border-radius:6px; border:1px solid var(--line) }}
.strip-label {{ font-size:12px; color:var(--ink2); margin-bottom:3px }}
pre {{ background:rgba(128,128,128,.14); padding:10px 12px; border-radius:8px; font-size:12px;
  overflow-x:auto; white-space:pre }}
.guide summary {{ cursor:pointer }}
.glance ul {{ margin:0; padding-left:4px; list-style:none }}
.glance li {{ margin:7px 0 }}
.guide li {{ margin:6px 0; color:var(--ink2) }}
.guide strong {{ color:var(--ink) }}
</style></head><body><div class="wrap">
<h1>episode-audit report</h1>
<p class="sub" title="{html_lib.escape(str(ds["root"]))}">{html_lib.escape(ds["root"].name)} · generated {datetime.now().strftime("%Y-%m-%d %H:%M")} · episode-audit {__version__}</p>
<div class="verdict {overall_cls}">{overall} — {n_fail} failed, {n_warn} need review, {n_pass} passed</div>
{glance_html}

<details class="check guide"><summary><strong>How to read this report</strong></summary>
<ul>
<li><strong>FAIL</strong> — the dataset is broken in a way that will corrupt training. Fix it and re-convert
before training; do not work around it.</li>
<li><strong>WARN</strong> — something needs a human decision. Usually a handful of specific episodes to
review and possibly exclude, or coverage that is thinner than you intended.</li>
<li><strong>PASS / SKIP</strong> — nothing to do. SKIP means the check could not run (e.g. the object
colour filter needs tuning for your object).</li>
<li><strong>Numeric validity / Frame ordering / Timestamps / Video frames &amp; fps</strong> — structural
integrity. A failure here usually means the recording or the conversion went wrong. A camera encoded at a
different fps than the dataset means images and joint states drift apart within each episode.</li>
<li><strong>Raw recording coverage</strong> (needs <code>--raw-dir</code>) — every raw recording should become
one episode. Recordings are dropped silently when a topic the converter needs never publishes.</li>
<li><strong>Joint step plausibility</strong> — the biggest single-frame movement of each joint. Real robots
move smoothly; a large jump means an encoder wraparound, a dropped frame, or a unit mix-up.</li>
<li><strong>Action vs. state separation</strong> — how far the commanded action sits from the measured
position. This is the single most important label check: if it is near zero, the policy is only learning
"stay where you are" and will memorise instead of generalise. Healthy teleop data shows a clear gap
because commands lead the arm's physical response.</li>
<li><strong>Per-arm activity</strong> — catches an arm that silently stopped being recorded in some episodes,
and an arm that is idle across the whole dataset (dead weight in the action vector).</li>
<li><strong>Start pose outliers / Recording started mid-task</strong> — frame 0 should be the rest pose. An
episode that starts with the arm already reaching was recorded late; the policy never starts that way on
the robot.</li>
<li><strong>Start pose clusters</strong> — the rest pose splits into two groups, usually two recording sessions
with different home poses. The model can use that as a shortcut instead of looking at the cameras.</li>
<li><strong>Grasp event detection</strong> — every pick demo should contain one clean gripper close.
Episodes without one are usually failed or aborted attempts and are worth removing.</li>
<li><strong>Image corruption scan</strong> — flags a frame that differs sharply from both neighbours while the
neighbours match each other: a one-off garbled or torn frame. Fast motion and skipped frames are not
flagged. Confirm flagged frames visually below.</li>
<li><strong>Frozen camera stream</strong> — the image stops changing while the joints keep moving: the camera
dropped out and the last frame was repeated, so the policy learns from a stale picture.</li>
<li><strong>Camera delivered frame rate</strong> — the video has the right number of frames, but some are copies
of the previous one because the camera could not keep up. Reports the rate each camera really delivered.</li>
<li><strong>Object placement coverage</strong> — where the object sat at the start of every demo, found by
colour on a static camera. <em>Always look at the detection preview first</em>: if any green box is not on
the object, the percentages are meaningless — tune the colour range (<code>--object-hsv-lower/upper</code>)
or the camera (<code>--workspace-camera</code>). A colour region only counts as the object if it is gone by the
end of the episode, so static background of a similar colour is ignored; detections far from the main
cluster are dropped and listed. A tight cluster means the policy will only work near those positions, no
matter how clean everything else is — a data-collection property, not a bug you can fix in code.</li>
<li><strong>Episode quality outliers (IQR)</strong> — the lerobot-dataset-quality metrics computed from the
recorded actions: length, median jerk (overall smoothness), p95 jerk (isolated spikes from quick
corrections), peak velocity, static fraction (hesitations / dead time) and distance of the final action from
the average end pose. An episode is flagged when it falls outside Q1−k·IQR / Q3+k·IQR on a metric
(<code>--k-iqr</code>, lower = stricter). One flag is usually fine; several together mark an unusual demo.</li>
<li><strong>Episodes to remove</strong> — every per-episode flag from the whole report merged and ranked,
with copy-pasteable <code>lerobot-edit-dataset</code> commands. Deletion writes a new
<code>_clean</code> copy and re-indexes the remaining episodes, so look at the flagged ones in
<code>lerobot-dataset-viz</code> first.</li>
<li><strong>Filmstrips</strong> — the catch-all. Automated checks cannot see a wrong object, a person in
frame, a bumped camera, or a demo that simply went badly. Scan these.</li>
</ul>
</details>

{"".join(body)}
<p class="sub" style="margin-top:40px">Generated by episode-audit. Episode quality metrics ported from
lerobot-dataset-quality (huggingface/lerobot PR #3762).</p>
</div></body></html>"""
    out.write_text(html, encoding="utf-8")
