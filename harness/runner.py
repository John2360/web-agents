"""Experiment runner — orchestrates agents, tasks, and metrics collection."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Load env vars — later files override earlier ones
_project_root = Path(__file__).resolve().parent.parent
for env_file in [".env.example", ".env", ".env.local"]:
    env_path = _project_root / env_file
    if env_path.exists():
        load_dotenv(env_path, override=True)

from agents.base import ActionType, AutonomousAgent, BaseAgent
from benchmarks.registry import BaseTask, discover_tasks, get_task
from harness.browser import BrowserConfig, ManagedBrowser
from harness.metrics import MetricsCollector, MetricsConfig, RunMetrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def load_agent(agent_name: str) -> BaseAgent | AutonomousAgent:
    """Dynamically import and instantiate an agent by name.

    Expects agents/<name>/agent.py to contain a class that subclasses
    BaseAgent or AutonomousAgent.
    """
    module = importlib.import_module(f"agents.{agent_name}.agent")
    for attr_name in dir(module):
        obj = getattr(module, attr_name)
        if isinstance(obj, type) and obj not in (BaseAgent, AutonomousAgent):
            if issubclass(obj, (BaseAgent, AutonomousAgent)):
                return obj()
    raise ImportError(
        f"No BaseAgent or AutonomousAgent subclass found in agents.{agent_name}.agent"
    )


async def run_single_stepped(
    agent: BaseAgent,
    task: BaseTask,
    browser_config: BrowserConfig,
    metrics_config: MetricsConfig,
    run_index: int,
    screenshot_dir: Path | None = None,
) -> RunMetrics:
    """Execute one run with a step-by-step agent (we control the browser)."""
    agent.reset()
    collector = MetricsCollector(metrics_config)
    browser = ManagedBrowser(browser_config)

    await browser.launch()
    try:
        await task.setup(browser)
        collector.start()

        step = 0
        done = False
        recent_actions: list[str] = []  # Track for loop detection

        while step < task.max_steps and not done:
            observation = await browser.get_observation(
                step=step,
                task_goal=task.goal,
                screenshot_dir=screenshot_dir,
            )

            # Get actions — batch if supported, single otherwise
            if agent.supports_batch:
                actions = await agent.act_batch(observation)
            else:
                actions = [await agent.act(observation)]

            for action in actions:
                if action.type == ActionType.DONE:
                    collector.record_action(
                        {"step": step, "type": action.type.value, "metadata": action.metadata}
                    )
                    done = True
                    break

                # Loop blocking — if same action repeated 3+ times, skip it
                action_sig = f"{action.type.value}:{action.selector}:{action.text}"
                repeat_count = sum(1 for a in recent_actions[-4:] if a == action_sig)
                if repeat_count >= 3:
                    blocked_msg = (
                        f"ACTION BLOCKED: '{action.type.value}' on '{action.selector}' "
                        f"was repeated {repeat_count + 1} times with no effect. "
                        f"This element is not responding. You MUST try a completely "
                        f"different element or approach."
                    )
                    if hasattr(agent, "report_error"):
                        agent.report_error(blocked_msg)
                    collector.record_action({
                        "step": step, "type": "blocked",
                        "selector": action.selector, "reason": blocked_msg,
                    })
                    break

                error = await browser.execute_action(action)
                recent_actions.append(action_sig)

                action_record = {
                    "step": step,
                    "type": action.type.value,
                    "selector": action.selector,
                    "text": action.text,
                    "metadata": action.metadata,
                }
                if error:
                    action_record["error"] = error
                    if hasattr(agent, "report_error"):
                        agent.report_error(error)
                    collector.record_action(action_record)
                    break  # Stop batch on error
                collector.record_action(action_record)

            step += 1

        result = await task.evaluate(browser)
    finally:
        await browser.close()
        task.teardown()

    return collector.finalize(
        task_name=task.name,
        agent_name=type(agent).__module__,
        run_index=run_index,
        score=result.score,
        input_tokens=agent.token_usage.input_tokens,
        output_tokens=agent.token_usage.output_tokens,
    )


async def run_single_autonomous(
    agent: AutonomousAgent,
    task: BaseTask,
    metrics_config: MetricsConfig,
    run_index: int,
) -> RunMetrics:
    """Execute one run with an autonomous agent (it controls its own browser)."""
    agent.reset()
    collector = MetricsCollector(metrics_config)
    collector.start()

    try:
        # Start any required services (e.g. local site server) and get URL
        start_url = task.prepare()

        # Let the autonomous agent run
        auto_result = await agent.run(
            url=start_url, goal=task.goal, max_steps=task.max_steps
        )

        for action_entry in auto_result.actions_log:
            collector.record_action(action_entry)

        # Evaluate by getting the agent's page
        page = await agent.get_page()

        # Wrap the page in a ManagedBrowser for evaluation
        eval_browser = ManagedBrowser.__new__(ManagedBrowser)
        eval_browser.page = page
        eval_browser.config = BrowserConfig()
        eval_browser._playwright = None
        eval_browser._browser = None
        eval_browser._context = None

        result = await task.evaluate(eval_browser)
    finally:
        await agent.cleanup()
        task.teardown()

    return collector.finalize(
        task_name=task.name,
        agent_name=type(agent).__module__,
        run_index=run_index,
        score=result.score,
        input_tokens=agent.token_usage.input_tokens,
        output_tokens=agent.token_usage.output_tokens,
    )


async def run_experiment(config_path: str) -> list[RunMetrics]:
    """Run a full experiment from a YAML config file."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    exp = config.get("experiment", {})
    experiment_name = exp.get("name", "unnamed")
    runs_per_task = exp.get("runs_per_task", 1)

    browser_cfg = BrowserConfig(**config.get("browser", {}))
    metrics_cfg = MetricsConfig(**config.get("metrics", {}))

    agent_names: list[str] = config.get("agents", [])
    task_names: list[str] = config.get("tasks", [])

    discover_tasks()

    all_metrics: list[RunMetrics] = []
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    for agent_name in agent_names:
        agent = load_agent(agent_name)
        for task_name in task_names:
            task = get_task(task_name)
            for run_idx in range(runs_per_task):
                print(
                    f"[{agent_name}] {task_name} run {run_idx + 1}/{runs_per_task}...",
                    flush=True,
                )

                screenshot_dir = (
                    RESULTS_DIR
                    / experiment_name
                    / f"{agent_name}_{task_name}_run{run_idx}"
                    / "screenshots"
                )

                if agent.autonomous:
                    metrics = await run_single_autonomous(
                        agent=agent,  # type: ignore[arg-type]
                        task=task,
                        metrics_config=metrics_cfg,
                        run_index=run_idx,
                    )
                else:
                    # Human agents need a visible browser
                    run_browser_cfg = browser_cfg
                    if agent_name == "human":
                        from dataclasses import replace
                        run_browser_cfg = replace(browser_cfg, headless=False)

                    metrics = await run_single_stepped(
                        agent=agent,  # type: ignore[arg-type]
                        task=task,
                        browser_config=run_browser_cfg,
                        metrics_config=metrics_cfg,
                        run_index=run_idx,
                        screenshot_dir=screenshot_dir,
                    )

                all_metrics.append(metrics)

                print(
                    f"  score={metrics.score:.2f}  steps={metrics.steps}  "
                    f"time={metrics.wall_time_seconds:.1f}s  cost=${metrics.estimated_cost_usd:.4f}"
                )

    # Save results
    output_path = RESULTS_DIR / f"{experiment_name}_{timestamp}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump([m.to_dict() for m in all_metrics], f, indent=2)

    print(f"\nResults saved to {output_path}")
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run web agent benchmarks")
    parser.add_argument(
        "--config", required=True, help="Path to experiment YAML config"
    )
    args = parser.parse_args()
    asyncio.run(run_experiment(args.config))


if __name__ == "__main__":
    main()
