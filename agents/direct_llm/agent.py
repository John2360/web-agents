"""Direct LLM agent — our own step-by-step agent using the accessibility tree.

This is a baseline agent we fully control: it receives the accessibility tree
from our managed browser on each step and asks an LLM to choose the next action.
No external agent framework — just raw LLM calls with our observation format.

This serves as our "control" in experiments: same LLM, but our own prompting
and observation strategy vs. what browser-use/Stagehand do.

Requires env vars:
  - OPENAI_API_KEY (if using OpenAI)
  - ANTHROPIC_API_KEY (if using Anthropic)

Config (set via agent_config in YAML):
  direct_llm:
    model: "gpt-4o"
    provider: "openai"       # "openai" or "anthropic"
"""

from __future__ import annotations

import json
import os
from typing import Any

from agents.base import Action, ActionType, BaseAgent, Observation, TokenUsage

SYSTEM_PROMPT = """\
You are a web navigation agent. You receive the current page state as an accessibility tree \
and must decide the next action to take to complete the user's goal.

Available actions (respond with exactly one JSON object):
- {"action": "click", "selector": "<CSS selector>"}
- {"action": "type", "selector": "<CSS selector>", "text": "<text to type>"}
- {"action": "go_to", "url": "<URL>"}
- {"action": "scroll", "direction": "up" or "down"}
- {"action": "wait"}
- {"action": "done"}

Rules:
- Use CSS selectors based on IDs, data attributes, roles, or visible text from the tree.
- If form fields need filling, use "type" with the field's selector.
- Use "done" when the task is complete or you're certain you cannot proceed.
- Think step by step about what to do, then output ONLY a JSON action object.
- Do NOT wrap the JSON in markdown code blocks.
"""


def _build_user_message(observation: Observation) -> str:
    parts = [
        f"## Goal\n{observation.task_goal}",
        f"## Current Page\nURL: {observation.url}\nTitle: {observation.title}",
        f"## Accessibility Tree\n{observation.accessibility_tree[:15000]}",
        f"## Step {observation.step}",
        "What is your next action? Respond with a single JSON object.",
    ]
    return "\n\n".join(parts)


def _parse_action(text: str) -> Action:
    """Parse the LLM's JSON response into an Action."""
    # Find JSON in the response
    text = text.strip()
    # Try to extract JSON if wrapped in other text
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return Action(type=ActionType.DONE, metadata={"error": "Failed to parse LLM response"})

    action_type = data.get("action", "done").lower()

    match action_type:
        case "click":
            return Action(type=ActionType.CLICK, selector=data.get("selector"))
        case "type":
            return Action(
                type=ActionType.TYPE,
                selector=data.get("selector"),
                text=data.get("text", ""),
            )
        case "go_to":
            return Action(type=ActionType.GO_TO, url=data.get("url"))
        case "scroll":
            return Action(type=ActionType.SCROLL, direction=data.get("direction", "down"))
        case "wait":
            return Action(type=ActionType.WAIT)
        case _:
            return Action(type=ActionType.DONE, metadata=data)


class DirectLLMAgent(BaseAgent):

    def __init__(
        self,
        model: str = "gpt-4o",
        provider: str = "openai",
    ) -> None:
        super().__init__()
        self.model = model
        self.provider = provider
        self._messages: list[dict[str, str]] = []

    async def act(self, observation: Observation) -> Action:
        user_msg = _build_user_message(observation)

        # First step: include system prompt
        if observation.step == 0:
            self._messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        self._messages.append({"role": "user", "content": user_msg})

        if self.provider == "anthropic":
            response_text, usage = await self._call_anthropic()
        else:
            response_text, usage = await self._call_openai()

        self.token_usage += usage
        self._messages.append({"role": "assistant", "content": response_text})

        # Keep conversation manageable — sliding window of last 10 exchanges
        if len(self._messages) > 22:  # system + 10 pairs of user/assistant
            self._messages = [self._messages[0]] + self._messages[-20:]

        return _parse_action(response_text)

    async def _call_openai(self) -> tuple[str, TokenUsage]:
        from openai import AsyncOpenAI

        client = AsyncOpenAI()
        response = await client.chat.completions.create(
            model=self.model,
            messages=self._messages,  # type: ignore[arg-type]
            temperature=0,
            max_tokens=500,
        )
        text = response.choices[0].message.content or ""
        usage = TokenUsage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )
        return text, usage

    async def _call_anthropic(self) -> tuple[str, TokenUsage]:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic()
        # Anthropic doesn't use system in messages — extract it
        system_content = ""
        messages = []
        for msg in self._messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                messages.append(msg)

        response = await client.messages.create(
            model=self.model,
            system=system_content,
            messages=messages,  # type: ignore[arg-type]
            temperature=0,
            max_tokens=500,
        )
        text = response.content[0].text if response.content else ""
        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return text, usage

    def reset(self) -> None:
        super().reset()
        self._messages = []
