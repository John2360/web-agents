"""Browser-use agent adapter.

Wraps the browser-use framework (https://github.com/browser-use/browser-use)
to work with our benchmarking harness. browser-use manages its own browser
via CDP and runs autonomously.

Requires env vars:
  - OPENAI_API_KEY (if using OpenAI models)
  - ANTHROPIC_API_KEY (if using Anthropic models)
  - GOOGLE_API_KEY (if using Google Gemini models)

Config (set via agent_config in YAML):
  browser_use:
    model: "gemini-2.5-flash"    # or "gpt-4o", "claude-sonnet-4-20250514", etc.
    provider: "gemini"           # "openai", "anthropic", or "gemini"
    use_vision: true             # whether to send screenshots to the LLM
"""

from __future__ import annotations

import os
from typing import Any

from agents.base import AutonomousAgent, AutonomousResult, TokenUsage


class BrowserUseAgent(AutonomousAgent):

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        provider: str = "gemini",
        use_vision: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.provider = provider
        self.use_vision = use_vision
        self._browser_session = None
        self._playwright = None
        self._bu_agent = None

    def _make_llm(self):
        if self.provider == "gemini":
            from browser_use.llm.google.chat import ChatGoogle

            return ChatGoogle(model=self.model)
        elif self.provider == "anthropic":
            from browser_use import ChatAnthropic

            return ChatAnthropic(model=self.model)
        else:
            from browser_use import ChatOpenAI

            return ChatOpenAI(model=self.model)

    async def run(self, url: str, goal: str, max_steps: int) -> AutonomousResult:
        from browser_use import Agent, BrowserSession

        self._browser_session = BrowserSession(
            headless=True,
            keep_alive=True,
        )

        llm = self._make_llm()

        actions_log: list[dict[str, Any]] = []
        step_counter = [0]

        async def on_step_end(agent):
            step_counter[0] += 1
            output = agent.state.last_model_output
            if output:
                actions_log.append({
                    "step": step_counter[0],
                    "type": "browser_use_action",
                    "thinking": output.thinking if hasattr(output, "thinking") else None,
                    "next_goal": output.next_goal if hasattr(output, "next_goal") else None,
                })

        self._bu_agent = Agent(
            task=f"Navigate to {url} and complete this task: {goal}",
            llm=llm,
            browser_session=self._browser_session,
            use_vision=self.use_vision,
            calculate_cost=True,
        )

        result = await self._bu_agent.run(
            max_steps=max_steps,
            on_step_end=on_step_end,
        )

        # Extract token usage
        if result.usage:
            self.token_usage = TokenUsage(
                input_tokens=result.usage.total_prompt_tokens,
                output_tokens=result.usage.total_completion_tokens,
            )

        return AutonomousResult(
            steps_taken=step_counter[0],
            actions_log=actions_log,
        )

    async def get_page(self):
        """Get a Playwright page connected to browser-use's browser for evaluation."""
        if self._browser_session is None:
            raise RuntimeError("No browser session — was run() called?")

        from playwright.async_api import async_playwright

        # Connect to browser-use's browser via CDP
        cdp_url = self._browser_session.cdp_url
        if not cdp_url:
            raise RuntimeError("No CDP URL available from browser-use session.")

        self._playwright = await async_playwright().start()
        browser = await self._playwright.chromium.connect_over_cdp(cdp_url)
        contexts = browser.contexts
        if contexts:
            pages = contexts[0].pages
            if pages:
                return pages[-1]

        raise RuntimeError("No pages found in browser-use's browser.")

    async def cleanup(self) -> None:
        if self._browser_session:
            try:
                await self._browser_session.stop()
            except Exception:
                pass
            self._browser_session = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None

    def reset(self) -> None:
        super().reset()
        self._bu_agent = None
