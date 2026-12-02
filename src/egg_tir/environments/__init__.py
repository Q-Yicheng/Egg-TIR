"""Built-in micro-worlds and the public environment registry."""

from __future__ import annotations

from typing import Callable

from .base import Environment, Episode, ExpertEvent, Score, Task, ToolResult, ToolStatus
from .reverse import ReverseEnvironment
from .search import SearchEnvironment
from .stateful import StatefulEnvironment
from .symbolic import SymbolicEnvironment
from .tools import Argument, Sandbox, Tool, ToolError, ToolRegistry, parse_call
from .wrappers import (
    AllowedToolsEpisode,
    BudgetEpisode,
    EpisodeWrapper,
    FaultConfig,
    FaultEpisode,
    RewardShaping,
    ShapedEpisode,
    WrappedEnvironment,
)

_factories: dict[str, Callable[..., Environment]] = {
    "reverse": ReverseEnvironment,
    "symbolic": SymbolicEnvironment,
    "search": SearchEnvironment,
    "stateful": StatefulEnvironment,
}


def register_environment(name: str, factory: Callable[..., Environment]) -> None:
    """Register an environment factory for use by programmatic or CLI configs."""
    if not name or name.strip() != name:
        raise ValueError("Environment name must be nonempty and trimmed")
    if name in _factories:
        raise ValueError(f"Environment already registered: {name!r}")
    _factories[name] = factory


def environment_names() -> tuple[str, ...]:
    return tuple(sorted(_factories))


def make_environment(name: str, **options: object) -> Environment:
    factory = _factories.get(name)
    if factory is None:
        available = ", ".join(environment_names())
        raise ValueError(f"Unknown environment {name!r}; available environments are {available}")
    return factory(**options)


__all__ = [
    "AllowedToolsEpisode",
    "Argument",
    "BudgetEpisode",
    "Environment",
    "Episode",
    "EpisodeWrapper",
    "ExpertEvent",
    "FaultConfig",
    "FaultEpisode",
    "ReverseEnvironment",
    "RewardShaping",
    "Sandbox",
    "Score",
    "SearchEnvironment",
    "ShapedEpisode",
    "StatefulEnvironment",
    "SymbolicEnvironment",
    "Task",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "ToolStatus",
    "WrappedEnvironment",
    "environment_names",
    "make_environment",
    "parse_call",
    "register_environment",
]
