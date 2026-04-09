"""Generate self-contained HTML reports for human review of benchmark results.

Usage:
    python -m analysis.report results/experiment.json
    # → results/experiment_report.html
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from analysis.review import HumanReview, get_review_path, load_reviews


def _encode_image(path: Path, max_width: int = 800) -> str:
    """Read an image and return a base64 data URI."""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _find_screenshots(results_path: Path, result: dict) -> list[Path]:
    """Find screenshot files for a run."""
    results_dir = results_path.parent
    experiment_name = results_path.stem.rsplit("_", 2)[0]

    agent_short = (
        result["agent_name"].split(".")[-2]
        if "." in result["agent_name"]
        else result["agent_name"]
    )
    run_dir = (
        results_dir
        / experiment_name
        / f"{agent_short}_{result['task_name']}_run{result['run_index']}"
        / "screenshots"
    )
    if run_dir.exists():
        return sorted(run_dir.glob("*.png"))
    return []


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _render_actions(actions: list[dict]) -> str:
    rows = []
    for i, action in enumerate(actions):
        step = action.get("step", i)
        atype = _escape(str(action.get("type", "?")))
        thinking = _escape(str(action.get("thinking", "") or ""))
        goal = _escape(str(action.get("next_goal", "") or ""))
        meta = _escape(str(action.get("metadata", "") or ""))

        detail = goal or meta or ""
        thinking_html = ""
        if thinking:
            thinking_html = f"""
            <details><summary>💭 Reasoning</summary>
            <p class="thinking">{thinking}</p>
            </details>"""

        rows.append(f"""
        <tr>
            <td>{step}</td>
            <td><code>{atype}</code></td>
            <td>{detail}{thinking_html}</td>
        </tr>""")

    return "\n".join(rows) if rows else "<tr><td colspan='3'>No actions recorded</td></tr>"


def _render_screenshots(screenshots: list[Path]) -> str:
    if not screenshots:
        return "<p class='muted'>No screenshots available for this run.</p>"

    images = []
    for path in screenshots:
        data_uri = _encode_image(path)
        name = path.name
        images.append(f"""
        <div class="screenshot">
            <img src="{data_uri}" alt="{name}" loading="lazy">
            <span class="caption">{name}</span>
        </div>""")

    return f'<div class="screenshot-gallery">{"".join(images)}</div>'


def _render_review(review: HumanReview | None, automated_score: float) -> str:
    if not review:
        return '<p class="muted">Not yet reviewed by a human.</p>'

    delta = review.human_score - automated_score
    sign = "+" if delta >= 0 else ""
    delta_class = "agree" if abs(delta) < 0.2 else "disagree"

    notes_html = f"<p><strong>Notes:</strong> {_escape(review.notes)}</p>" if review.notes else ""
    tags_html = ""
    if review.tags:
        tags_html = '<p><strong>Tags:</strong> ' + " ".join(
            f'<span class="tag">{_escape(t)}</span>' for t in review.tags
        ) + "</p>"

    return f"""
    <div class="review-box">
        <div class="scores">
            <span>Human: <strong>{review.human_score:.2f}</strong></span>
            <span>Auto: <strong>{automated_score:.2f}</strong></span>
            <span class="{delta_class}">Δ {sign}{delta:.2f}</span>
        </div>
        <p>Reviewer: {_escape(review.reviewer)} · {review.timestamp[:10]}</p>
        {notes_html}
        {tags_html}
    </div>"""


def generate_report(results_path: Path) -> Path:
    with open(results_path) as f:
        results = json.load(f)

    reviews = load_reviews(results_path)
    review_map: dict[tuple, HumanReview] = {}
    for r in reviews:
        review_map[(r.task_name, r.agent_name, r.run_index)] = r

    runs_html = []
    for i, result in enumerate(results):
        agent_short = (
            result["agent_name"].split(".")[-2]
            if "." in result["agent_name"]
            else result["agent_name"]
        )
        screenshots = _find_screenshots(results_path, result)
        review = review_map.get(
            (result["task_name"], result["agent_name"], result["run_index"])
        )

        score_class = (
            "score-high" if result["score"] >= 0.7
            else "score-mid" if result["score"] >= 0.4
            else "score-low"
        )

        runs_html.append(f"""
        <div class="run" id="run-{i}">
            <div class="run-header">
                <h2>{agent_short} → {result["task_name"]}</h2>
                <span class="badge {score_class}">{result["score"]:.2f}</span>
            </div>
            <div class="run-meta">
                Run {result["run_index"]} · {result["steps"]} steps ·
                {result["wall_time_seconds"]:.1f}s · ${result["estimated_cost_usd"]:.4f} ·
                {result["input_tokens"]:,} in / {result["output_tokens"]:,} out tokens
            </div>

            <h3>Actions</h3>
            <table class="actions-table">
                <thead><tr><th>Step</th><th>Action</th><th>Details</th></tr></thead>
                <tbody>{_render_actions(result.get("actions", []))}</tbody>
            </table>

            <h3>Screenshots</h3>
            {_render_screenshots(screenshots)}

            <h3>Human Review</h3>
            {_render_review(review, result["score"])}
        </div>""")

    # Summary table
    summary_rows = []
    for result in results:
        agent_short = (
            result["agent_name"].split(".")[-2]
            if "." in result["agent_name"]
            else result["agent_name"]
        )
        review = review_map.get(
            (result["task_name"], result["agent_name"], result["run_index"])
        )
        human_col = f"{review.human_score:.2f}" if review else "—"
        summary_rows.append(
            f"<tr><td>{agent_short}</td><td>{result['task_name']}</td>"
            f"<td>{result['run_index']}</td><td>{result['score']:.2f}</td>"
            f"<td>{human_col}</td><td>{result['steps']}</td>"
            f"<td>{result['wall_time_seconds']:.1f}s</td>"
            f"<td>${result['estimated_cost_usd']:.4f}</td></tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Benchmark Report: {results_path.stem}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
       background: #f5f5f5; color: #333; line-height: 1.6; padding: 2rem; max-width: 1200px; margin: 0 auto; }}
h1 {{ font-size: 1.5rem; margin-bottom: 1rem; }}
h2 {{ font-size: 1.1rem; margin: 0; }}
h3 {{ font-size: 0.95rem; margin: 1rem 0 0.5rem; color: #555; }}
.summary-table {{ width: 100%; border-collapse: collapse; margin-bottom: 2rem; background: white;
                  border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.summary-table th {{ background: #2563eb; color: white; padding: 0.6rem 1rem; text-align: left; font-size: 0.85rem; }}
.summary-table td {{ padding: 0.5rem 1rem; border-bottom: 1px solid #eee; font-size: 0.85rem; }}
.summary-table tr:hover {{ background: #f0f7ff; }}
.run {{ background: white; border-radius: 8px; padding: 1.5rem; margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.run-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem; }}
.run-meta {{ font-size: 0.8rem; color: #888; margin-bottom: 1rem; }}
.badge {{ padding: 0.2rem 0.8rem; border-radius: 12px; font-weight: 600; font-size: 0.9rem; }}
.score-high {{ background: #dcfce7; color: #166534; }}
.score-mid {{ background: #fef9c3; color: #854d0e; }}
.score-low {{ background: #fee2e2; color: #991b1b; }}
.actions-table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
.actions-table th {{ background: #f8fafc; padding: 0.4rem 0.8rem; text-align: left; border-bottom: 2px solid #e2e8f0; }}
.actions-table td {{ padding: 0.4rem 0.8rem; border-bottom: 1px solid #f1f5f9; vertical-align: top; }}
.actions-table code {{ background: #e2e8f0; padding: 0.1rem 0.4rem; border-radius: 3px; font-size: 0.8rem; }}
details {{ margin-top: 0.3rem; }}
summary {{ cursor: pointer; color: #2563eb; font-size: 0.8rem; }}
.thinking {{ font-size: 0.8rem; color: #666; margin: 0.3rem 0; padding: 0.5rem; background: #f8fafc; border-radius: 4px; }}
.screenshot-gallery {{ display: flex; gap: 0.5rem; overflow-x: auto; padding: 0.5rem 0; }}
.screenshot {{ flex-shrink: 0; }}
.screenshot img {{ max-height: 200px; border-radius: 4px; border: 1px solid #e2e8f0; }}
.caption {{ display: block; font-size: 0.7rem; color: #888; text-align: center; margin-top: 0.2rem; }}
.muted {{ color: #999; font-size: 0.85rem; font-style: italic; }}
.review-box {{ background: #f0f7ff; border: 1px solid #bfdbfe; border-radius: 6px; padding: 1rem; }}
.scores {{ display: flex; gap: 1.5rem; font-size: 0.9rem; margin-bottom: 0.5rem; }}
.agree {{ color: #166534; font-weight: 600; }}
.disagree {{ color: #991b1b; font-weight: 600; }}
.tag {{ background: #e2e8f0; padding: 0.1rem 0.5rem; border-radius: 3px; font-size: 0.8rem; }}
.nav {{ position: sticky; top: 0; background: white; padding: 0.8rem 1rem; margin: -2rem -2rem 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1); z-index: 10; display: flex; gap: 0.5rem; flex-wrap: wrap; }}
.nav a {{ font-size: 0.8rem; padding: 0.2rem 0.6rem; background: #f1f5f9; border-radius: 4px;
          color: #2563eb; text-decoration: none; }}
.nav a:hover {{ background: #e2e8f0; }}
</style>
</head>
<body>

<div class="nav">
    {"".join(f'<a href="#run-{i}">{results[i]["task_name"]}</a>' for i in range(len(results)))}
</div>

<h1>Benchmark Report: {_escape(results_path.stem)}</h1>

<table class="summary-table">
<thead><tr><th>Agent</th><th>Task</th><th>Run</th><th>Auto</th><th>Human</th><th>Steps</th><th>Time</th><th>Cost</th></tr></thead>
<tbody>{"".join(summary_rows)}</tbody>
</table>

{"".join(runs_html)}

</body>
</html>"""

    output_path = results_path.with_name(results_path.stem + "_report.html")
    with open(output_path, "w") as f:
        f.write(html)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HTML benchmark report")
    parser.add_argument("file", help="Results JSON file")
    args = parser.parse_args()

    results_path = Path(args.file)
    output = generate_report(results_path)
    print(f"Report generated: {output}")


if __name__ == "__main__":
    main()
