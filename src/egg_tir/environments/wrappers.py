"""Composable episode wrappers for synthetic failures, limits, and rewards."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from math import isfinite
from random import Random
from typing import Literal

from .base import Environment, Episode, ExpertEvent, Score, Task, ToolResult
from .tools import tool_name


class EpisodeWrapper:
    def __init__(self, inner: Episode):
        self.inner = inner

    def call(self, text: str) -> ToolResult:
        return self.inner.call(text)

    def finish(self, answer: str | None) -> Score:
        return self.inner.finish(answer)


@dataclass(frozen=True)
class FaultConfig:
    error_probability: float = 0.0
    timeout_probability: float = 0.0

    def __post_init__(self) -> None:
        if not (
            0 <= self.error_probability <= 1
            and 0 <= self.timeout_probability <= 1
            and self.error_probability + self.timeout_probability <= 1
        ):
            raise ValueError("Fault probabilities must be nonnegative and sum to at most 1")


class FaultEpisode(EpisodeWrapper):
    """Inject faults before the wrapped tool runs, leaving its state intact."""

    def __init__(
        self,
        inner: Episode,
        seed: int,
        config: FaultConfig = FaultConfig(),
        *,
        first_status: Literal["ERR", "TOUT"] | None = None,
    ):
        super().__init__(inner)
        if first_status not in (None, "ERR", "TOUT"):
            raise ValueError("The first fault must be ERR or TOUT")
        self._rng = Random(seed)
        self._config = config
        self._first_status = first_status

    def call(self, text: str) -> ToolResult:
        draw = self._rng.random()
        first, self._first_status = self._first_status, None
        if first == "ERR" or (first is None and draw < self._config.error_probability):
            return ToolResult(tool_name(text), "ERR", "transient failure")
        fault_probability = self._config.error_probability + self._config.timeout_probability
        if first == "TOUT" or draw < fault_probability:
            return ToolResult(tool_name(text), "TOUT", "transient timeout")
        return super().call(text)


class BudgetEpisode(EpisodeWrapper):
    def __init__(self, inner: Episode, max_calls: int):
        super().__init__(inner)
        if max_calls < 0:
            raise ValueError("Call budget must be nonnegative")
        self._max_calls = max_calls
        self._attempts = 0

    def call(self, text: str) -> ToolResult:
        self._attempts += 1
        if self._attempts > self._max_calls:
            return ToolResult(tool_name(text), "REJ", "call budget exhausted")
        return super().call(text)


def _allowed_tool_names(tools: Collection[str]) -> frozenset[str]:
    if isinstance(tools, str) or not isinstance(tools, Collection):
        raise ValueError("allowed_tools must be a collection of tool names")
    names = set()
    for name in tools:
        normalized = tool_name(name) if isinstance(name, str) else "?"
        if normalized == "?" or normalized != name.upper():
            raise ValueError(f"Invalid allowed tool name: {name!r}")
        names.add(normalized)
    return frozenset(names)


class AllowedToolsEpisode(EpisodeWrapper):
    """Reject calls to tools outside the episode's configured allowlist."""

    def __init__(self, inner: Episode, allowed_tools: Collection[str]):
        super().__init__(inner)
        self._allowed = _allowed_tool_names(allowed_tools)

    def call(self, text: str) -> ToolResult:
        name = tool_name(text)
        if name not in self._allowed:
            return ToolResult(name, "REJ", "tool disabled")
        return super().call(text)


@dataclass(frozen=True)
class RewardShaping:
    call_cost: float = 0.0
    format_bonus: float = 0.0

    def __post_init__(self) -> None:
        if any(not isfinite(value) or value < 0 for value in (self.call_cost, self.format_bonus)):
            raise ValueError("Shaping coefficients must be finite and nonnegative")


class ShapedEpisode(EpisodeWrapper):
    def __init__(self, inner: Episode, config: RewardShaping):
        super().__init__(inner)
        self._config = config
        self._attempts = 0

    def call(self, text: str) -> ToolResult:
        self._attempts += 1
        return super().call(text)

    def finish(self, answer: str | None) -> Score:
        base = super().finish(answer)
        bonus = self._config.format_bonus if answer and answer.strip() else 0.0
        return Score(base.reward + bonus - self._config.call_cost * self._attempts, base.success)


@dataclass(frozen=True)
class WrappedEnvironment:
    """Apply shaping, budget and allowlist checks, then fault injection."""

    inner: Environment
    fault: FaultConfig | None = None
    max_calls: int | None = None
    shaping: RewardShaping | None = None
    allowed_tools: Collection[str] | None = None

    def __post_init__(self) -> None:
        if self.max_calls is not None and self.max_calls < 0:
            raise ValueError("Call budget must be nonnegative")
        if self.allowed_tools is not None:
            object.__setattr__(self, "allowed_tools", _allowed_tool_names(self.allowed_tools))

    @property
    def expert_styles(self) -> tuple[str, ...]:
        return getattr(self.inner, "expert_styles", ("tools",))

    def sample(self, rng: Random) -> Task:
        return self.inner.sample(rng)

    @property
    def sample_stratum(self) -> Callable[[Random, str], Task] | None:
        return getattr(self.inner, "sample_stratum", None)

    def start(self, task: Task, seed: int) -> Episode:
        episode = self.inner.start(task, seed)
        if self.fault is not None:
            episode = FaultEpisode(episode, seed ^ 0x5F4D2F71, self.fault)
        if self.allowed_tools is not None:
            episode = AllowedToolsEpisode(episode, self.allowed_tools)
        if self.max_calls is not None:
            episode = BudgetEpisode(episode, self.max_calls)
        if self.shaping is not None:
            episode = ShapedEpisode(episode, self.shaping)
        return episode

    def expert(self, task: Task, style: str) -> Iterable[ExpertEvent]:
        return self.inner.expert(task, style)
