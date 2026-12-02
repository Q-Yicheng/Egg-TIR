"""Full, interval, and observation-dependent string reversal benchmarks."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from random import Random
from typing import ClassVar

from .base import ExpertEvent, Task, content_id, expert_steps
from .tools import Argument, Sandbox, Tool, ToolError, ToolRegistry

_LENGTHS = {"direct": (2, 5), "span": (5, 10), "chain": (7, 14)}
_MINIMUM = {"direct": 2, "span": 3, "chain": 4}


def _reverse(text: str, start: int, stop: int) -> str:
    return text[:start] + text[start:stop][::-1] + text[stop:]


@dataclass(frozen=True)
class _Puzzle:
    text: str
    first_span: tuple[int, int] | None = None
    hidden_key: str | None = None


@dataclass
class _State:
    puzzle: _Puzzle
    text: str
    phase: int = 0
    index: int | None = None


def _tool_reverse(state: _State, start: int, stop: int) -> str:
    if not 0 <= start < stop <= len(state.text):
        raise ToolError("span outside text")
    if state.puzzle.hidden_key is not None:
        expected = state.puzzle.first_span if state.phase == 0 else (state.index, len(state.text))
        if state.phase not in (0, 2) or (start, stop) != expected:
            raise ToolError("follow the chain", "REJ")
        state.phase += 1
    state.text = _reverse(state.text, start, stop)
    return state.text


def _locate(state: _State) -> str:
    key = state.puzzle.hidden_key
    if key is None or state.phase not in (1, 2):
        raise ToolError("LOC follows the first reversal", "REJ")
    state.index = state.text.index(key)
    state.phase = 2
    return str(state.index)


def _chain_completed(_: Task, state: object, __: str | None) -> bool:
    return isinstance(state, _State) and state.phase == 3


_REV = Tool("REV", (Argument("start", int), Argument("stop", int)), _tool_reverse)
_LOC = Tool("LOC", (), _locate)


class ReverseEnvironment:
    """Sample three reversal strata with configurable alphabets and lengths.

    Intervals are zero-based and half-open. The direct stratum has an empty
    registry, the span stratum offers optional execution, and a chain succeeds
    after taking the ordered REV, LOC, REV actions and submitting the exact text.
    """

    expert_styles: ClassVar[tuple[str, ...]] = ("direct", "think", "tools", "retry")

    def __init__(
        self,
        tiers: Sequence[str] = ("direct", "span", "chain"),
        weights: Sequence[float] | Mapping[str, float] | None = None,
        lengths: Mapping[str, Sequence[int]] | None = None,
        alphabet: str = "0123456789",
    ):
        if isinstance(tiers, str) or not tiers or len(set(tiers)) != len(tiers):
            raise ValueError("tiers must be a nonempty sequence of distinct reversal strata")
        if any(tier not in _LENGTHS for tier in tiers):
            raise ValueError("reversal tiers are direct, span, and chain")
        if not isinstance(alphabet, str) or not alphabet.isascii() or not alphabet.isalnum():
            raise ValueError("alphabet must contain ASCII letters or digits")
        if len(alphabet) < 2 or len(set(alphabet)) != len(alphabet):
            raise ValueError("alphabet must have at least two distinct symbols with no repetitions")

        self.tiers = tuple(tiers)
        self.alphabet = alphabet
        self.lengths = _LENGTHS.copy()
        for tier, bounds in (lengths or {}).items():
            if tier not in _MINIMUM or len(bounds) != 2 or any(type(n) is not int for n in bounds):
                raise ValueError(f"Invalid length range for {tier!r}")
            low, high = bounds
            if not _MINIMUM[tier] <= low <= high:
                raise ValueError(f"Invalid length range for {tier!r}")
            self.lengths[tier] = (low, high)
        self.weights = self._weights(weights)

    def _weights(self, weights: Sequence[float] | Mapping[str, float] | None) -> tuple[float, ...]:
        if weights is None:
            return (1.0,) * len(self.tiers)
        if isinstance(weights, Mapping):
            if set(weights) != set(self.tiers):
                raise ValueError("weight keys must match the active reversal tiers")
            weights = [weights[tier] for tier in self.tiers]
        chances = tuple(weights)
        if len(chances) != len(self.tiers) or any(not math.isfinite(p) or p < 0 for p in chances):
            raise ValueError("weights must be finite and nonnegative, one per reversal tier")
        if not math.isfinite(sum(chances)) or sum(chances) == 0:
            raise ValueError("weights must have a finite positive total")
        return chances

    def sample(self, rng: Random) -> Task:
        return self.sample_stratum(rng, rng.choices(self.tiers, self.weights, k=1)[0])

    def sample_stratum(self, rng: Random, stratum: str) -> Task:
        if stratum not in self.tiers:
            raise ValueError(f"Inactive reversal stratum {stratum!r}")
        length = rng.randint(*self.lengths[stratum])
        if stratum == "chain":
            return self._sample_chain(rng, length)
        text = "".join(rng.choices(self.alphabet, k=length))
        if stratum == "direct":
            prompt = f"Reverse {text}"
            return Task(prompt, text[::-1], _Puzzle(text), content_id("reverse", prompt), stratum)
        start = rng.randrange(length - 2)
        stop = rng.randrange(start + 2, length + 1)
        if start == 0 and stop == length:
            stop -= 1
        prompt = f"{text} REV [{start},{stop})"
        return Task(
            prompt, _reverse(text, start, stop), _Puzzle(text, (start, stop)),
            content_id("reverse", prompt), stratum,
        )

    def _sample_chain(self, rng: Random, length: int) -> Task:
        # Use two nontrivial, distinct spans. The hidden key is a two-character
        # substring of the first result, which guarantees a legal suffix start.
        while True:
            text = "".join(rng.choices(self.alphabet, k=length))
            start = rng.randrange(length - 2)
            stop = rng.randrange(start + 2, length + 1)
            first = _reverse(text, start, stop)
            if first == text:
                continue
            keys = []
            for key in dict.fromkeys(first[i:i + 2] for i in range(length - 1)):
                index = first.index(key)
                if (index, length) != (start, stop) and first[index:] != first[index:][::-1]:
                    keys.append((key, index))
            if keys:
                break
        key, index = rng.choice(keys)
        answer = _reverse(first, index, length)
        prompt = f"{text} REV [{start},{stop}); LOC; REV [LOC,{length})"
        puzzle = _Puzzle(text, (start, stop), key)
        return Task(prompt, answer, puzzle, content_id("reverse", prompt, key), "chain")

    def start(self, task: Task, seed: int) -> Sandbox:
        puzzle = self._puzzle(task)
        tools = () if task.stratum == "direct" else (_REV,)
        chain = task.stratum == "chain"
        if chain:
            tools = (_REV, _LOC)
        registry = ToolRegistry(tools)
        return Sandbox(
            task, registry, _State(puzzle, puzzle.text), verify=_chain_completed if chain else None
        )

    def expert(self, task: Task, style: str) -> Iterable[ExpertEvent]:
        puzzle = self._puzzle(task)
        if puzzle.first_span is None:
            return expert_steps(task.answer, (), style, "Read backward", direct=True)
        start, stop = puzzle.first_span
        calls = [f"REV {start} {stop}"]
        if puzzle.hidden_key is not None:
            first = _reverse(puzzle.text, start, stop)
            index = first.index(puzzle.hidden_key)
            calls.extend(("LOC", f"REV {index} {len(first)}"))
        thought = "Use LOC" if task.stratum == "chain" else "Within span"
        return expert_steps(task.answer, calls, style, thought, direct=task.stratum == "span")

    @staticmethod
    def _puzzle(task: Task) -> _Puzzle:
        if not isinstance(task.data, _Puzzle):
            raise ValueError("Expected a reversal task")
        return task.data
