from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MetricsConfig:
    token_cost_per_1k_input: float = 0.003
    token_cost_per_1k_output: float = 0.015


@dataclass
class RunMetrics:
    task_name: str = ""
    agent_name: str = ""
    run_index: int = 0
    score: float = 0.0
    steps: int = 0
    wall_time_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetricsCollector:
    """Collects timing and token metrics for a single run."""

    def __init__(self, config: MetricsConfig | None = None) -> None:
        self.config = config or MetricsConfig()
        self._start_time: float | None = None
        self._actions: list[dict[str, Any]] = []

    def start(self) -> None:
        self._start_time = time.monotonic()
        self._actions = []

    def record_action(self, action_dict: dict[str, Any]) -> None:
        self._actions.append(action_dict)

    def finalize(
        self,
        task_name: str,
        agent_name: str,
        run_index: int,
        score: float,
        input_tokens: int,
        output_tokens: int,
    ) -> RunMetrics:
        elapsed = time.monotonic() - (self._start_time or time.monotonic())
        cost = (
            (input_tokens / 1000) * self.config.token_cost_per_1k_input
            + (output_tokens / 1000) * self.config.token_cost_per_1k_output
        )

        return RunMetrics(
            task_name=task_name,
            agent_name=agent_name,
            run_index=run_index,
            score=score,
            steps=len(self._actions),
            wall_time_seconds=round(elapsed, 3),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=round(cost, 6),
            actions=self._actions,
        )
