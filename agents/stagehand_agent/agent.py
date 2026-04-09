"""Stagehand agent adapter.

Wraps Browserbase's Stagehand framework (https://github.com/browserbase/stagehand-python)
to work with our benchmarking harness. Uses the execute() autonomous agent mode.

Stagehand can run in "local" mode (no Browserbase account needed) or "remote" mode.

Requires env vars:
  - OPENAI_API_KEY or ANTHROPIC_API_KEY (for LLM calls)
  - For remote mode: BROWSERBASE_API_KEY, BROWSERBASE_PROJECT_ID

Config (set via agent_config in YAML):
  stagehand_agent:
    model: "openai/gpt-4o"       # or "anthropic/claude-sonnet-4-6"
    server: "local"               # "local" or "remote"
    mode: "dom"                   # "dom", "hybrid", or "cua"
"""

from __future__ import annotations

import os
from typing import Any

from agents.base import AutonomousAgent, AutonomousResult, TokenUsage


class StagehandAgent(AutonomousAgent):

    def __init__(
        self,
        model: str = "openai/gpt-4o",
        server: str = "local",
        mode: str = "dom",
    ) -> None:
        super().__init__()
        self.model = model
        self.server = server
        self.mode = mode
        self._client = None
        self._session = None

    async def run(self, url: str, goal: str, max_steps: int) -> AutonomousResult:
        from stagehand import AsyncStagehand

        client_kwargs: dict[str, Any] = {
            "server": self.server,
        }

        # For local mode, provide the model API key
        if self.server == "local":
            # Stagehand local needs the API key for LLM calls
            if self.model.startswith("openai/"):
                client_kwargs["model_api_key"] = os.environ.get("OPENAI_API_KEY", "")
            elif self.model.startswith("anthropic/"):
                client_kwargs["model_api_key"] = os.environ.get("ANTHROPIC_API_KEY", "")
            client_kwargs["local_headless"] = True
        else:
            client_kwargs["model_api_key"] = os.environ.get(
                "OPENAI_API_KEY", os.environ.get("ANTHROPIC_API_KEY", "")
            )
            client_kwargs["browserbase_api_key"] = os.environ.get(
                "BROWSERBASE_API_KEY", ""
            )
            client_kwargs["browserbase_project_id"] = os.environ.get(
                "BROWSERBASE_PROJECT_ID", ""
            )

        self._client = AsyncStagehand(**client_kwargs)
        self._session = await self._client.sessions.start(model_name=self.model)

        # Navigate to the starting URL
        await self._session.navigate(url=url)

        # Run the autonomous agent
        response = await self._session.execute(
            execute_options={
                "instruction": goal,
                "max_steps": float(max_steps),
            },
            agent_config={
                "model": self.model,
                "mode": self.mode,
            },
        )

        # Extract results
        actions_log: list[dict[str, Any]] = []
        steps_taken = 0

        if response.data and response.data.result:
            result = response.data.result
            if result.actions:
                for i, action in enumerate(result.actions):
                    actions_log.append({
                        "step": i,
                        "type": getattr(action, "type", "unknown"),
                        "instruction": getattr(action, "instruction", ""),
                        "reasoning": getattr(action, "reasoning", ""),
                    })
                steps_taken = len(result.actions)

            # Token usage
            if result.usage:
                self.token_usage = TokenUsage(
                    input_tokens=int(result.usage.input_tokens or 0),
                    output_tokens=int(result.usage.output_tokens or 0),
                )

        return AutonomousResult(
            steps_taken=steps_taken,
            actions_log=actions_log,
        )

    async def get_page(self):
        """Get the Playwright page from Stagehand's session.

        Stagehand manages its own browser, but we can access the page
        for evaluation via the session's page attribute.
        """
        if self._session is None:
            raise RuntimeError("No session — was run() called?")

        # Stagehand sessions expose the page
        if hasattr(self._session, "page") and self._session.page:
            return self._session.page

        raise RuntimeError("Could not access Stagehand's page for evaluation.")

    async def cleanup(self) -> None:
        if self._session:
            try:
                await self._session.end()
            except Exception:
                pass
            self._session = None
        if self._client:
            try:
                await self._client.close()
            except Exception:
                pass
            self._client = None

    def reset(self) -> None:
        super().reset()
        self._session = None
        self._client = None
