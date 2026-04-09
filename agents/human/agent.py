"""Human benchmark agent.

Opens a real browser for a human to complete the task manually.
Times the human, then runs the same automated evaluators so results
are directly comparable with AI agents.
"""

from __future__ import annotations

import asyncio
import time

from agents.base import Action, ActionType, BaseAgent, Observation


class HumanAgent(BaseAgent):
    """A 'agent' that hands control to a human in a visible browser.

    The harness calls act() in a loop. On the first call we print
    instructions and wait for the human to press Enter when done.
    All subsequent calls return DONE.
    """

    def __init__(self) -> None:
        super().__init__()
        self._started = False
        self._step_count = 0

    async def act(self, observation: Observation) -> Action:
        if not self._started:
            self._started = True
            print()
            print("=" * 60)
            print("  HUMAN BENCHMARK")
            print("=" * 60)
            print(f"  Task: {observation.task_goal}")
            print(f"  URL:  {observation.url}")
            print()
            print("  Complete the task in the browser window.")
            print("  Press ENTER here when you're done.")
            print("=" * 60)

            # Wait for human to press Enter (run in executor to not block)
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, input)

            self._step_count = 1
            return Action(type=ActionType.DONE, metadata={"reason": "human completed"})

        return Action(type=ActionType.DONE)

    def reset(self) -> None:
        super().reset()
        self._started = False
        self._step_count = 0
