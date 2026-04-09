"""Run our agent against real-world sites and collect failure data.

Captures detailed logs of what the agent sees, does, and where it fails
so we can analyze patterns and improve the agent.
"""

import asyncio
import base64
import json
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

_root = Path(__file__).resolve().parent
for env_file in [".env.example", ".env", ".env.local"]:
    env_path = _root / env_file
    if env_path.exists():
        load_dotenv(env_path, override=True)

from agents.annotated_vision.agent import AnnotatedVisionAgent
from agents.annotated_vision.annotator import annotate_screenshot, format_element_list
from agents.base import ActionType
from harness.browser import BrowserConfig, ManagedBrowser

REAL_WORLD_TASKS = [
    {
        "name": "wikipedia_search",
        "goal": "Search Wikipedia for 'Large Language Model' and find when GPT-3 was released",
        "url": "https://en.wikipedia.org",
        "max_steps": 10,
        "difficulty": "easy",
    },
    {
        "name": "hackernews_top",
        "goal": "Find the title and URL of the #1 story on Hacker News right now",
        "url": "https://news.ycombinator.com",
        "max_steps": 5,
        "difficulty": "easy",
    },
    {
        "name": "github_repo",
        "goal": "Find how many stars the 'browser-use/browser-use' repository has on GitHub",
        "url": "https://github.com/browser-use/browser-use",
        "max_steps": 5,
        "difficulty": "easy",
    },
    {
        "name": "duckduckgo_search",
        "goal": "Search DuckDuckGo for 'best python web framework 2026' and click the first result",
        "url": "https://duckduckgo.com",
        "max_steps": 8,
        "difficulty": "medium",
    },
    {
        "name": "weather_lookup",
        "goal": "Find the current temperature in San Francisco on weather.gov",
        "url": "https://forecast.weather.gov/MapClick.php?lat=37.7749&lon=-122.4194",
        "max_steps": 5,
        "difficulty": "medium",
    },
    {
        "name": "united_refund",
        "goal": "Find the status of a United Airlines refund number 49811984. Navigate to Help, then Refunds.",
        "url": "https://www.united.com",
        "max_steps": 15,
        "difficulty": "hard",
    },
    {
        "name": "amazon_search",
        "goal": "Search Amazon for 'USB-C cable' and find the price of the first result",
        "url": "https://www.amazon.com",
        "max_steps": 10,
        "difficulty": "hard",
    },
]


async def run_task(task: dict) -> dict:
    """Run a single real-world task and return detailed results."""
    name = task["name"]
    print(f"\n{'='*60}")
    print(f"  TASK: {name} [{task['difficulty']}]")
    print(f"  Goal: {task['goal']}")
    print(f"  URL:  {task['url']}")
    print(f"{'='*60}")

    agent = AnnotatedVisionAgent()
    headless = "--headless" in sys.argv
    browser = ManagedBrowser(BrowserConfig(headless=headless, timeout=15_000))

    result = {
        "name": name,
        "goal": task["goal"],
        "url": task["url"],
        "difficulty": task["difficulty"],
        "max_steps": task["max_steps"],
        "steps_taken": 0,
        "completed": False,
        "actions": [],
        "errors": [],
        "final_url": "",
        "input_tokens": 0,
        "output_tokens": 0,
    }

    try:
        await browser.launch()

        # Navigate
        try:
            await browser.page.goto(task["url"], wait_until="domcontentloaded", timeout=15_000)
        except Exception as e:
            try:
                await browser.page.goto(task["url"], wait_until="commit", timeout=15_000)
            except Exception as e2:
                result["errors"].append(f"Navigation failed: {e2}")
                print(f"  ❌ Navigation failed: {e2}")
                return result

        await asyncio.sleep(1)  # Let page settle

        step = 0
        while step < task["max_steps"]:
            try:
                observation = await browser.get_observation(step=step, task_goal=task["goal"])
            except Exception as e:
                result["errors"].append(f"Step {step}: Observation failed: {e}")
                print(f"  [{step}] ❌ Observation failed: {str(e)[:60]}")
                break

            try:
                if agent.supports_batch:
                    actions = await agent.act_batch(observation)
                else:
                    actions = [await agent.act(observation)]
            except Exception as e:
                result["errors"].append(f"Step {step}: Agent error: {e}")
                print(f"  [{step}] ❌ Agent error: {str(e)[:60]}")
                step += 1
                continue

            done = False
            for action in actions:
                action_record = {
                    "step": step,
                    "type": action.type.value,
                    "selector": action.selector,
                    "text": action.text,
                }

                if action.type == ActionType.DONE:
                    done = True
                    result["completed"] = True
                    action_record["done_reason"] = action.metadata.get("reason", "")
                    result["actions"].append(action_record)
                    print(f"  [{step}] ✅ done")
                    break

                detail = ""
                if action.selector:
                    detail += f" → {action.selector}"
                if action.text:
                    detail += f' "{action.text[:40]}"'
                print(f"  [{step}] {action.type.value}{detail}")

                try:
                    error = await browser.execute_action(action)
                except Exception as e:
                    error = str(e)

                if error:
                    short_err = str(error)[:80]
                    action_record["error"] = short_err
                    result["errors"].append(f"Step {step}: {short_err}")
                    print(f"       ❌ {short_err}")
                    if hasattr(agent, "report_error"):
                        agent.report_error(str(error))
                    break

                result["actions"].append(action_record)

            if done:
                break
            step += 1

        result["steps_taken"] = step + 1
        result["input_tokens"] = agent.token_usage.input_tokens
        result["output_tokens"] = agent.token_usage.output_tokens

        try:
            result["final_url"] = browser.page.url
        except Exception:
            result["final_url"] = "(browser closed)"

    except Exception as e:
        result["errors"].append(f"Unexpected: {e}")
        print(f"  ❌ Unexpected error: {e}")
    finally:
        try:
            await browser.close()
        except Exception:
            pass

    status = "✅" if result["completed"] else "❌"
    print(f"\n  {status} Steps: {result['steps_taken']} | "
          f"Errors: {len(result['errors'])} | "
          f"Tokens: {result['input_tokens']:,} in / {result['output_tokens']:,} out")
    print(f"  Final URL: {result['final_url']}")

    return result


async def main():
    # Allow filtering by task name or difficulty
    filter_arg = sys.argv[1] if len(sys.argv) > 1 else None

    tasks = REAL_WORLD_TASKS
    if filter_arg:
        if filter_arg in ("easy", "medium", "hard"):
            tasks = [t for t in tasks if t["difficulty"] == filter_arg]
        else:
            tasks = [t for t in tasks if filter_arg in t["name"]]

    print(f"\nRunning {len(tasks)} real-world tasks...")

    results = []
    for task in tasks:
        result = await run_task(task)
        results.append(result)

    # Save results
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = _root / "results" / f"real_world_{timestamp}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n\n{'='*70}")
    print(f"REAL-WORLD TEST SUMMARY")
    print(f"{'='*70}")
    print(f"{'Task':<25} {'Diff':<8} {'Done':>5} {'Steps':>6} {'Errors':>7} {'Tokens':>10}")
    print("-" * 70)

    total_done = 0
    total_errors = 0
    for r in results:
        status = "✅" if r["completed"] else "❌"
        total_done += r["completed"]
        total_errors += len(r["errors"])
        tokens = r["input_tokens"] + r["output_tokens"]
        print(f"{r['name']:<25} {r['difficulty']:<8} {status:>5} {r['steps_taken']:>6} "
              f"{len(r['errors']):>7} {tokens:>10,}")

    print("-" * 70)
    print(f"{'TOTAL':<25} {'':8} {total_done}/{len(results):>3} "
          f"{'':>6} {total_errors:>7}")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
