"""Debug runner — runs a single task with verbose logging of all agent I/O."""

import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(".env.local"), override=True)

from agents.annotated_vision.agent import AnnotatedVisionAgent, _parse_response
from agents.annotated_vision.annotator import (
    annotate_screenshot,
    format_element_list,
    inspect_element,
)
from agents.base import ActionType
from benchmarks.registry import discover_tasks, get_task
from harness.browser import BrowserConfig, ManagedBrowser


async def debug_task(task_name: str, max_steps: int = 15):
    discover_tasks()
    task = get_task(task_name)

    browser = ManagedBrowser(BrowserConfig(headless=True))
    await browser.launch()
    await task.setup(browser)

    agent = AnnotatedVisionAgent()
    page = browser.page

    print(f"{'='*80}")
    print(f"DEBUG RUN: {task_name}")
    print(f"Goal: {task.goal}")
    print(f"URL: {page.url}")
    print(f"{'='*80}\n")

    for step in range(max_steps):
        print(f"\n{'─'*80}")
        print(f"STEP {step}")
        print(f"{'─'*80}")
        print(f"  URL: {page.url}")

        # Annotate
        img_bytes, elements = await annotate_screenshot(page)
        element_list = format_element_list(elements)

        print(f"\n  📋 ELEMENTS ({len(elements)}):")
        for el in elements:
            print(f"    [{el.index}] <{el.tag}> selector='{el.selector}' text='{el.text[:40]}'")

        # Build observation
        obs = type("Obs", (), {
            "url": page.url,
            "title": await page.title(),
            "accessibility_tree": "",
            "screenshot_path": None,
            "step": step,
            "task_goal": task.goal,
            "_page": page,
        })()

        # Call act — but let's trace what happens inside
        import base64
        img_b64 = base64.b64encode(img_bytes).decode("ascii")

        history_context = ""
        if agent._history:
            history_context = "\nPrevious actions:\n" + "\n".join(agent._history[-5:]) + "\n"

        user_message = (
            f"Goal: {obs.task_goal}\n"
            f"Current URL: {obs.url}\n"
            f"Step: {obs.step}\n"
            f"{history_context}\n"
            f"Interactive elements on page:\n{element_list}\n\n"
            f"What is your next action?"
        )

        # Inspect loop
        inspect_context = ""
        for inspect_round in range(agent.MAX_INSPECTS_PER_STEP):
            full_message = user_message
            if inspect_context:
                full_message += f"\n\n{inspect_context}\n\nNow choose your action:"

            print(f"\n  🤖 LLM CALL (inspect round {inspect_round}):")
            print(f"  Prompt length: {len(full_message)} chars")

            response_text, usage = await agent._call_llm(full_message, img_b64)
            agent.token_usage += usage

            print(f"  📤 LLM RESPONSE: '{response_text.strip()}'")
            print(f"  Tokens: {usage.input_tokens} in / {usage.output_tokens} out")

            action, inspect_idx = _parse_response(response_text, elements)

            if inspect_idx is not None:
                el = next((e for e in elements if e.index == inspect_idx), None)
                if el:
                    print(f"\n  🔍 INSPECT element [{inspect_idx}] selector='{el.selector}':")
                    result = await inspect_element(page, el.selector)
                    print(f"  {result}")
                    inspect_context += f"\n[Inspected element {inspect_idx}]\n{result}"
                    agent._history.append(f"inspect {inspect_idx}")
                else:
                    print(f"  ❌ Element {inspect_idx} not found!")
                    inspect_context += f"\nElement {inspect_idx} not found on page."
                continue

            # Got an action
            if action:
                agent._history.append(response_text.strip().split("\n")[0])
                print(f"\n  ⚡ ACTION: {action.type.value} selector='{action.selector}' text='{action.text}'")

                if action.type == ActionType.DONE:
                    print(f"\n  🏁 Agent said DONE")
                    break

                error = await browser.execute_action(action)
                if error:
                    print(f"  ❌ EXECUTION ERROR: {error}")
                else:
                    print(f"  ✅ Action executed successfully")
                break
        else:
            print(f"  ⚠️ Max inspects reached, waiting")

        if action and action.type == ActionType.DONE:
            break

        await asyncio.sleep(0.3)

    # Evaluate
    print(f"\n{'='*80}")
    print("EVALUATION")
    result = await task.evaluate(browser)
    print(f"  Score: {result.score}")
    print(f"  Reason: {result.reason}")
    print(f"  Total tokens: {agent.token_usage.input_tokens} in / {agent.token_usage.output_tokens} out")
    print(f"{'='*80}")

    await browser.close()
    task.teardown()


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "flight_booking"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    asyncio.run(debug_task(task, steps))
