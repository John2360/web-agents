"""Naive baseline agent that always marks the task as done immediately.

This serves as a skeleton and a lower-bound baseline for benchmarks.
Replace the `act` method with actual logic to create a real agent.
"""

from agents.base import Action, ActionType, BaseAgent, Observation


class NaiveAgent(BaseAgent):
    async def act(self, observation: Observation) -> Action:
        # Baseline: immediately give up. Real agents override this.
        return Action(type=ActionType.DONE, metadata={"reason": "naive baseline"})
