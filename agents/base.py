from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ActionType(str, Enum):
    CLICK = "click"
    TYPE = "type"
    GO_TO = "go_to"
    SEARCH = "search"
    SCROLL = "scroll"
    WAIT = "wait"
    DONE = "done"


@dataclass
class Action:
    type: ActionType
    selector: str | None = None
    text: str | None = None
    url: str | None = None
    direction: str | None = None  # "up" or "down" for scroll
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Observation:
    url: str
    title: str
    accessibility_tree: str
    screenshot_path: str | None = None
    html: str | None = None
    step: int = 0
    task_goal: str = ""


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __iadd__(self, other: TokenUsage) -> TokenUsage:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        return self


@dataclass
class AutonomousResult:
    """Result from an autonomous agent run."""
    steps_taken: int = 0
    actions_log: list[dict[str, Any]] = field(default_factory=list)


class BaseAgent(ABC):
    """Abstract base class for step-by-step web agents.

    These agents receive observations from our managed browser and return
    individual actions. The harness controls the browser and step loop.

    Agents can optionally override `act_batch()` to return multiple actions
    from a single LLM call. The harness will execute them sequentially,
    stopping early if one fails or completes the task.
    """

    # If True, the runner uses run_autonomous() instead of the step loop.
    autonomous: bool = False

    # If True, the harness calls act_batch() instead of act().
    supports_batch: bool = False

    def __init__(self) -> None:
        self.token_usage = TokenUsage()

    @abstractmethod
    async def act(self, observation: Observation) -> Action:
        """Given the current page state, decide the next action."""
        ...

    async def act_batch(self, observation: Observation) -> list[Action]:
        """Return multiple actions to execute sequentially in one step.

        Override this for agents that can batch actions. Default falls back
        to act() returning a single action.
        """
        return [await self.act(observation)]

    def reset(self) -> None:
        """Reset agent state between task runs."""
        self.token_usage = TokenUsage()


class AutonomousAgent(ABC):
    """Base class for agents that manage their own browser and run autonomously.

    These wrap external frameworks (browser-use, Stagehand, etc.) that control
    the full browser lifecycle internally. The harness gives them a URL + goal,
    they run to completion, then the harness evaluates the result by connecting
    to the browser they leave open.
    """

    autonomous: bool = True

    def __init__(self) -> None:
        self.token_usage = TokenUsage()

    @abstractmethod
    async def run(self, url: str, goal: str, max_steps: int) -> AutonomousResult:
        """Run the agent on a task. Must leave the browser open for evaluation.

        The harness will call get_page() after this to evaluate the final state.
        """
        ...

    @abstractmethod
    async def get_page(self):
        """Return a Playwright Page object pointing to the agent's final browser state.

        The harness uses this to run the task's evaluate() method.
        """
        ...

    @abstractmethod
    async def cleanup(self) -> None:
        """Close the browser and release resources."""
        ...

    def reset(self) -> None:
        """Reset agent state between task runs."""
        self.token_usage = TokenUsage()
