"""Run an agent on any URL with a custom goal.

Usage:
    python run_agent.py "Go to https://example.com and find the contact email"
    python run_agent.py "Fill out the signup form" --url https://mysite.com/signup
    python run_agent.py "Search for headphones" --url http://127.0.0.1:8421/ecommerce/index.html --steps 20
    python run_agent.py "Book a flight" --agent direct_llm --provider openai --model gpt-4o
"""

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load env vars
_root = Path(__file__).resolve().parent
for env_file in [".env.example", ".env", ".env.local"]:
    env_path = _root / env_file
    if env_path.exists():
        load_dotenv(env_path, override=True)

from agents.base import ActionType
from harness.browser import BrowserConfig, ManagedBrowser


async def run(
    goal: str,
    url: str | None,
    agent_name: str,
    model: str,
    provider: str,
    max_steps: int,
    headless: bool,
):
    # Import and instantiate the agent
    if agent_name == "annotated_vision":
        from agents.annotated_vision.agent import AnnotatedVisionAgent
        agent = AnnotatedVisionAgent(model=model, provider=provider)
    elif agent_name == "direct_llm":
        from agents.direct_llm.agent import DirectLLMAgent
        agent = DirectLLMAgent(model=model, provider=provider)
    elif agent_name == "browser_use":
        # browser-use is autonomous — run it differently
        await _run_browser_use(goal, url, model, provider, max_steps)
        return
    else:
        print(f"Unknown agent: {agent_name}")
        sys.exit(1)

    browser = ManagedBrowser(BrowserConfig(headless=headless, timeout=30_000))
    await browser.launch()

    # Set a realistic user agent to avoid bot detection on real sites
    await browser.page.set_extra_http_headers({
        "Accept-Language": "en-US,en;q=0.9",
    })

    # Navigate to starting URL if provided
    if url:
        try:
            await browser.page.goto(url, wait_until="domcontentloaded", timeout=15_000)
        except Exception:
            # Some sites block on "load" — try with networkidle
            try:
                await browser.page.goto(url, wait_until="commit", timeout=15_000)
            except Exception as e:
                print(f"  ⚠️ Navigation issue: {e}")
                print(f"  Continuing anyway — page may have partially loaded.")
    else:
        # Extract URL from goal if it contains one
        import re
        import urllib.parse
        url_match = re.search(r'https?://\S+', goal)
        if url_match:
            await browser.page.goto(url_match.group())
        else:
            # No URL — start with a DuckDuckGo search
            search_query = urllib.parse.quote_plus(goal)
            search_url = f"https://duckduckgo.com/?q={search_query}"
            print(f"  No URL provided — searching DuckDuckGo...")
            try:
                await browser.page.goto(search_url, wait_until="domcontentloaded", timeout=15_000)
            except Exception:
                await browser.page.goto(search_url, wait_until="commit", timeout=15_000)
            await asyncio.sleep(3)  # Let search results load

            # Auto-navigate to first organic search result
            first_result = await browser.page.evaluate("""() => {
                const articles = document.querySelectorAll('article[id^="r1-"]');
                for (const art of articles) {
                    const link = art.querySelector('a[data-testid="result-title-a"]');
                    if (link && link.href) return link.href;
                }
                const links = document.querySelectorAll('[data-testid="result-title-a"]');
                if (links.length > 0) return links[0].href;
                return null;
            }""")
            if first_result:
                print(f"  Found result → {first_result}")
                try:
                    await browser.page.goto(first_result, wait_until="domcontentloaded", timeout=15_000)
                except Exception:
                    pass
                await asyncio.sleep(2)

    print(f"\n{'='*60}")
    print(f"  Agent: {agent_name} ({provider}/{model})")
    print(f"  Goal:  {goal}")
    print(f"  URL:   {browser.page.url}")
    print(f"  Steps: {max_steps} max")
    print(f"{'='*60}\n")

    step = 0
    recent_actions: list[str] = []

    while step < max_steps:
        try:
            observation = await browser.get_observation(
                step=step, task_goal=goal
            )
        except Exception as e:
            print(f"  [{step}] ⚠️ Could not observe page: {e}")
            break

        try:
            if agent.supports_batch:
                actions = await agent.act_batch(observation)
            else:
                actions = [await agent.act(observation)]
        except Exception as e:
            print(f"  [{step}] ⚠️ Agent error: {e}")
            step += 1
            continue

        done = False
        for action in actions:
            if action.type == ActionType.DONE:
                findings = action.metadata.get("findings", "")
                print(f"  [{step}] ✅ done")
                if findings:
                    print(f"\n{'─'*60}")
                    print(findings)
                    print(f"{'─'*60}")
                elif action.metadata:
                    print(f"  metadata: {action.metadata}")
                done = True
                break

            # Display action
            detail = ""
            if action.selector:
                detail += f" → {action.selector}"
            if action.text:
                detail += f' "{action.text[:50]}"'
            print(f"  [{step}] {action.type.value}{detail}")

            # Loop blocking
            action_sig = f"{action.type.value}:{action.selector}:{action.text}"
            repeat_count = sum(1 for a in recent_actions[-4:] if a == action_sig)
            if repeat_count >= 3:
                blocked_msg = (
                    f"ACTION BLOCKED: This action was repeated {repeat_count + 1} times. "
                    f"The element is not responding. Try a DIFFERENT element or approach."
                )
                print(f"       🚫 {blocked_msg}")
                if hasattr(agent, "report_error"):
                    agent.report_error(blocked_msg)
                break

            try:
                error = await browser.execute_action(action)
            except Exception as e:
                error = str(e)

            recent_actions.append(action_sig)

            if error:
                print(f"       ❌ {error[:100]}")
                if hasattr(agent, "report_error"):
                    agent.report_error(error)
                break

        if done:
            break
        step += 1

    print(f"\n  Finished in {step + 1} steps")
    print(f"  Tokens: {agent.token_usage.input_tokens:,} in / {agent.token_usage.output_tokens:,} out")
    try:
        print(f"  Final URL: {browser.page.url}")
    except Exception:
        print(f"  Final URL: (browser closed)")

    if not headless:
        print("\n  Browser is open. Press Enter to close.")
        await asyncio.get_event_loop().run_in_executor(None, input)

    await browser.close()


async def _run_browser_use(goal: str, url: str | None, model: str, provider: str, max_steps: int):
    """Run browser-use agent on a custom task."""
    from browser_use import Agent, BrowserSession

    if provider == "gemini":
        from browser_use.llm.google.chat import ChatGoogle
        llm = ChatGoogle(model=model)
    elif provider == "anthropic":
        from browser_use import ChatAnthropic
        llm = ChatAnthropic(model=model)
    else:
        from browser_use import ChatOpenAI
        llm = ChatOpenAI(model=model)

    task = goal
    if url:
        task = f"Navigate to {url} and {goal}"

    session = BrowserSession(headless=False, keep_alive=True)

    print(f"\n{'='*60}")
    print(f"  Agent: browser-use ({provider}/{model})")
    print(f"  Goal:  {goal}")
    if url:
        print(f"  URL:   {url}")
    print(f"  Steps: {max_steps} max")
    print(f"{'='*60}\n")

    agent = Agent(
        task=task,
        llm=llm,
        browser_session=session,
        use_vision=True,
    )

    result = await agent.run(max_steps=max_steps)

    print(f"\n  {'='*60}")
    print(f"  Result: {'Success' if result.is_done() else 'Not completed'}")
    if result.final_result():
        print(f"  Output: {result.final_result()[:500]}")
    if result.usage:
        print(f"  Tokens: {result.usage.total_prompt_tokens:,} in / {result.usage.total_completion_tokens:,} out")
    print(f"  {'='*60}")

    print("\n  Browser is open. Press Enter to close.")
    await asyncio.get_event_loop().run_in_executor(None, input)

    await session.stop()


def main():
    parser = argparse.ArgumentParser(
        description="Run a web agent on any URL with a custom goal",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("goal", help="What the agent should do")
    parser.add_argument("--url", help="Starting URL (or include in goal)")
    parser.add_argument("--agent", default="annotated_vision", choices=["annotated_vision", "direct_llm", "browser_use"])
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "openai", "anthropic"])
    parser.add_argument("--steps", type=int, default=30, help="Max steps (default: 30)")
    parser.add_argument("--headless", action="store_true", help="Run without visible browser")
    args = parser.parse_args()

    asyncio.run(run(
        goal=args.goal,
        url=args.url,
        agent_name=args.agent,
        model=args.model,
        provider=args.provider,
        max_steps=args.steps,
        headless=args.headless,
    ))


if __name__ == "__main__":
    main()
