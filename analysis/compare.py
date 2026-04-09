"""CLI tool to compare experiment results across runs.

Usage:
    python -m analysis.compare results/*.json
    python -m analysis.compare --human results/experiment.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, stdev


def load_results(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def summarize(results: list[dict]) -> None:
    """Print a summary table grouped by (agent, task)."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in results:
        key = (r["agent_name"], r["task_name"])
        groups.setdefault(key, []).append(r)

    header = f"{'Agent':<30} {'Task':<25} {'Runs':>4} {'Score':>8} {'Steps':>7} {'Time(s)':>8} {'Cost($)':>10}"
    print(header)
    print("-" * len(header))

    for (agent, task), runs in sorted(groups.items()):
        n = len(runs)
        scores = [r["score"] for r in runs]
        steps = [r["steps"] for r in runs]
        times = [r["wall_time_seconds"] for r in runs]
        costs = [r["estimated_cost_usd"] for r in runs]

        def fmt(vals: list[float]) -> str:
            m = mean(vals)
            s = stdev(vals) if len(vals) > 1 else 0.0
            return f"{m:.2f}±{s:.2f}"

        print(
            f"{agent:<30} {task:<25} {n:>4} "
            f"{fmt(scores):>8} {fmt(steps):>7} {fmt(times):>8} {fmt(costs):>10}"
        )


def compare_human(files: list[str]) -> None:
    """Compare human vs automated scores side by side."""
    from analysis.review import HumanReview, load_reviews

    all_pairs: list[tuple[dict, HumanReview | None]] = []

    for path_str in files:
        path = Path(path_str)
        results = load_results(path_str)
        reviews = load_reviews(path)
        review_map = {
            (r.task_name, r.agent_name, r.run_index): r for r in reviews
        }

        for result in results:
            key = (result["task_name"], result["agent_name"], result["run_index"])
            review = review_map.get(key)
            all_pairs.append((result, review))

    if not all_pairs:
        print("No results found.", file=sys.stderr)
        sys.exit(1)

    # Print detailed comparison
    header = f"{'Agent':<25} {'Task':<25} {'Run':>3} {'Auto':>6} {'Human':>6} {'Δ':>6} {'Notes'}"
    print(header)
    print("-" * 100)

    deltas = []
    disagreements = 0
    reviewed_count = 0

    for result, review in all_pairs:
        agent_short = (
            result["agent_name"].split(".")[-2]
            if "." in result["agent_name"]
            else result["agent_name"]
        )

        if review:
            reviewed_count += 1
            delta = review.human_score - result["score"]
            deltas.append(abs(delta))
            sign = "+" if delta >= 0 else ""

            if abs(delta) > 0.2:
                disagreements += 1

            notes_preview = review.notes[:40] if review.notes else ""
            print(
                f"{agent_short:<25} {result['task_name']:<25} {result['run_index']:>3} "
                f"{result['score']:>6.2f} {review.human_score:>6.2f} {sign}{delta:>5.2f} {notes_preview}"
            )
        else:
            print(
                f"{agent_short:<25} {result['task_name']:<25} {result['run_index']:>3} "
                f"{result['score']:>6.2f} {'--':>6} {'--':>6}"
            )

    # Summary statistics
    if deltas:
        print(f"\n{'='*60}")
        print(f"Evaluator Accuracy Summary")
        print(f"{'='*60}")
        print(f"  Runs reviewed:       {reviewed_count}/{len(all_pairs)}")
        print(f"  Mean absolute error: {mean(deltas):.3f}")
        print(f"  Max absolute error:  {max(deltas):.3f}")
        print(f"  Disagreements (>0.2): {disagreements}/{reviewed_count}")

        if reviewed_count > 0:
            auto_scores = [r["score"] for r, rev in all_pairs if rev]
            human_scores = [rev.human_score for _, rev in all_pairs if rev]
            auto_mean = mean(auto_scores)
            human_mean = mean(human_scores)
            print(f"  Mean auto score:     {auto_mean:.3f}")
            print(f"  Mean human score:    {human_mean:.3f}")
            print(f"  Auto bias:           {auto_mean - human_mean:+.3f} (negative = auto underscores)")
    else:
        print("\nNo human reviews found. Run: python -m analysis.review score <file> --reviewer <name>")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare experiment results")
    parser.add_argument("files", nargs="+", help="Result JSON files to compare")
    parser.add_argument(
        "--human", action="store_true", help="Compare human vs automated scores"
    )
    args = parser.parse_args()

    if args.human:
        compare_human(args.files)
    else:
        all_results: list[dict] = []
        for path in args.files:
            all_results.extend(load_results(path))

        if not all_results:
            print("No results found.", file=sys.stderr)
            sys.exit(1)

        summarize(all_results)


if __name__ == "__main__":
    main()
