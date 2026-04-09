"""Human review system for benchmark results.

Score agent runs manually and compare human vs automated evaluations.

Usage:
    python -m analysis.review score results/experiment.json --reviewer john
    python -m analysis.review status results/experiment.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class HumanReview:
    task_name: str
    agent_name: str
    run_index: int
    human_score: float
    automated_score: float
    reviewer: str
    notes: str = ""
    timestamp: str = ""
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def get_review_path(results_path: Path) -> Path:
    """Return the sidecar review file path for a results file."""
    return results_path.with_name(results_path.stem + "_reviews.json")


def load_reviews(results_path: Path) -> list[HumanReview]:
    review_path = get_review_path(results_path)
    if not review_path.exists():
        return []
    with open(review_path) as f:
        data = json.load(f)
    return [HumanReview(**r) for r in data]


def save_reviews(results_path: Path, reviews: list[HumanReview]) -> None:
    review_path = get_review_path(results_path)
    with open(review_path, "w") as f:
        json.dump([r.to_dict() for r in reviews], f, indent=2)


def save_review(results_path: Path, review: HumanReview) -> None:
    """Add or update a review (keyed by reviewer + task + agent + run)."""
    reviews = load_reviews(results_path)

    # Replace existing review from same reviewer for same run
    reviews = [
        r
        for r in reviews
        if not (
            r.reviewer == review.reviewer
            and r.task_name == review.task_name
            and r.agent_name == review.agent_name
            and r.run_index == review.run_index
        )
    ]
    reviews.append(review)
    save_reviews(results_path, reviews)


def load_results(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def _format_actions(actions: list[dict], max_actions: int = 10) -> str:
    """Format action log for display."""
    lines = []
    for i, action in enumerate(actions[:max_actions]):
        step = action.get("step", i)
        atype = action.get("type", "?")
        thinking = action.get("thinking", "")
        goal = action.get("next_goal", "")
        meta = action.get("metadata", {})

        line = f"  Step {step}: [{atype}]"
        if goal:
            line += f" → {goal[:80]}"
        elif meta:
            line += f" {meta}"
        lines.append(line)

        if thinking:
            lines.append(f"    💭 {thinking[:100]}")

    if len(actions) > max_actions:
        lines.append(f"  ... and {len(actions) - max_actions} more steps")

    return "\n".join(lines) if lines else "  (no actions recorded)"


def _find_screenshots(results_path: Path, result: dict) -> list[Path]:
    """Find screenshot files for a run."""
    results_dir = results_path.parent
    # Try to find the experiment directory
    experiment_name = results_path.stem.rsplit("_", 2)[0]  # strip timestamp

    agent_short = result["agent_name"].split(".")[-2] if "." in result["agent_name"] else result["agent_name"]
    run_dir = (
        results_dir
        / experiment_name
        / f"{agent_short}_{result['task_name']}_run{result['run_index']}"
        / "screenshots"
    )
    if run_dir.exists():
        return sorted(run_dir.glob("*.png"))
    return []


def interactive_review(results_path: Path, reviewer: str) -> None:
    """Walk through each run and prompt for human scores."""
    results = load_results(results_path)
    existing_reviews = load_reviews(results_path)

    # Build set of already-reviewed runs
    reviewed = {
        (r.task_name, r.agent_name, r.run_index, r.reviewer) for r in existing_reviews
    }

    total = len(results)
    reviewed_count = 0
    skipped = 0

    print(f"\n{'='*60}")
    print(f"Human Review: {results_path.name}")
    print(f"Reviewer: {reviewer}")
    print(f"Runs to review: {total}")
    print(f"{'='*60}\n")

    for i, result in enumerate(results):
        key = (result["task_name"], result["agent_name"], result["run_index"], reviewer)
        if key in reviewed:
            skipped += 1
            continue

        agent_short = result["agent_name"].split(".")[-2] if "." in result["agent_name"] else result["agent_name"]

        print(f"\n{'─'*60}")
        print(f"Run {i+1}/{total}: {agent_short} → {result['task_name']} (run {result['run_index']})")
        print(f"{'─'*60}")
        print(f"  Automated score: {result['score']:.2f}")
        print(f"  Steps: {result['steps']}  Time: {result['wall_time_seconds']:.1f}s  Cost: ${result['estimated_cost_usd']:.4f}")
        print()
        print("  Action log:")
        print(_format_actions(result.get("actions", [])))

        screenshots = _find_screenshots(results_path, result)
        if screenshots:
            print(f"\n  Screenshots ({len(screenshots)}):")
            for s in screenshots[:5]:
                print(f"    {s}")
            if len(screenshots) > 5:
                print(f"    ... and {len(screenshots) - 5} more")
        else:
            print("\n  (no screenshots available)")

        print()

        while True:
            try:
                score_input = input("  Human score (0.0-1.0, 's' to skip, 'q' to quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nReview interrupted.")
                return

            if score_input.lower() == "q":
                print(f"\nSaved {reviewed_count} reviews.")
                return
            if score_input.lower() == "s":
                break

            try:
                score = float(score_input)
                if not 0.0 <= score <= 1.0:
                    print("    Score must be between 0.0 and 1.0")
                    continue
            except ValueError:
                print("    Invalid input. Enter a number, 's', or 'q'.")
                continue

            notes = input("  Notes (optional): ").strip()

            tags_input = input("  Tags (comma-separated, optional): ").strip()
            tags = [t.strip() for t in tags_input.split(",") if t.strip()] if tags_input else []

            review = HumanReview(
                task_name=result["task_name"],
                agent_name=result["agent_name"],
                run_index=result["run_index"],
                human_score=score,
                automated_score=result["score"],
                reviewer=reviewer,
                notes=notes,
                timestamp=datetime.now(timezone.utc).isoformat(),
                tags=tags,
            )
            save_review(results_path, review)
            reviewed_count += 1

            delta = score - result["score"]
            sign = "+" if delta >= 0 else ""
            print(f"  ✓ Saved (human={score:.2f}, auto={result['score']:.2f}, Δ={sign}{delta:.2f})")
            break

    print(f"\nDone. Reviewed {reviewed_count} runs, skipped {skipped} already-reviewed.")
    review_path = get_review_path(results_path)
    print(f"Reviews saved to: {review_path}")


def show_status(results_path: Path) -> None:
    """Show review status for a results file."""
    results = load_results(results_path)
    reviews = load_reviews(results_path)

    review_map: dict[tuple, HumanReview] = {}
    for r in reviews:
        review_map[(r.task_name, r.agent_name, r.run_index)] = r

    print(f"\nReview status: {results_path.name}")
    print(f"{'Agent':<25} {'Task':<25} {'Run':>3} {'Auto':>6} {'Human':>6} {'Δ':>6} {'Reviewer':<10}")
    print("-" * 90)

    for result in results:
        key = (result["task_name"], result["agent_name"], result["run_index"])
        review = review_map.get(key)

        agent_short = result["agent_name"].split(".")[-2] if "." in result["agent_name"] else result["agent_name"]

        if review:
            delta = review.human_score - review.automated_score
            sign = "+" if delta >= 0 else ""
            print(
                f"{agent_short:<25} {result['task_name']:<25} {result['run_index']:>3} "
                f"{result['score']:>6.2f} {review.human_score:>6.2f} {sign}{delta:>5.2f} {review.reviewer:<10}"
            )
        else:
            print(
                f"{agent_short:<25} {result['task_name']:<25} {result['run_index']:>3} "
                f"{result['score']:>6.2f} {'--':>6} {'--':>6} {'--':<10}"
            )

    reviewed_count = len(review_map)
    total = len(results)
    print(f"\n{reviewed_count}/{total} runs reviewed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Human review of benchmark results")
    subparsers = parser.add_subparsers(dest="command", required=True)

    score_parser = subparsers.add_parser("score", help="Interactively score runs")
    score_parser.add_argument("file", help="Results JSON file")
    score_parser.add_argument("--reviewer", required=True, help="Reviewer name")

    status_parser = subparsers.add_parser("status", help="Show review status")
    status_parser.add_argument("file", help="Results JSON file")

    args = parser.parse_args()

    if args.command == "score":
        interactive_review(Path(args.file), args.reviewer)
    elif args.command == "status":
        show_status(Path(args.file))


if __name__ == "__main__":
    main()
