from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass

from harness.browser import ManagedBrowser


@dataclass
class TaskResult:
    score: float  # 0.0 to 1.0
    reason: str = ""


class BaseTask(ABC):
    name: str = ""
    description: str = ""
    start_url: str = ""
    max_steps: int = 20
    difficulty: str = "easy"  # easy, medium, hard

    def prepare(self) -> str:
        """Start any required services and return the start URL.

        Called before autonomous agents that manage their own browser.
        Default implementation just returns start_url. Override for tasks
        that need to start a local server.
        """
        return self.start_url

    @abstractmethod
    async def setup(self, browser: ManagedBrowser) -> None:
        """Navigate browser to the task's starting state."""
        ...

    @abstractmethod
    async def evaluate(self, browser: ManagedBrowser) -> TaskResult:
        """Evaluate whether the agent completed the task. Returns score 0.0-1.0."""
        ...

    def teardown(self) -> None:
        """Stop any services started in prepare(). Called after evaluation."""
        pass

    @property
    def goal(self) -> str:
        return self.description


_REGISTRY: dict[str, type[BaseTask]] = {}


def register_task(cls: type[BaseTask]) -> type[BaseTask]:
    """Decorator to register a task class."""
    _REGISTRY[cls.name] = cls
    return cls


def get_task(name: str) -> BaseTask:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown task: {name}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]()


def list_tasks() -> list[str]:
    return list(_REGISTRY.keys())


def discover_tasks() -> None:
    """Import all modules in benchmarks.tasks to trigger @register_task decorators."""
    import benchmarks.tasks as pkg

    for _, module_name, _ in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"benchmarks.tasks.{module_name}")
