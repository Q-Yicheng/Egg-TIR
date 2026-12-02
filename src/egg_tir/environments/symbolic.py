"""Digit transformations with direct and state-dependent tool solutions."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import ClassVar, Iterable

from .base import ExpertEvent, Task, content_id, expert_steps
from .tools import Argument, Sandbox, Tool, ToolError, ToolRegistry


def _reverse(digits: str, start: int, stop: int) -> str:
    return digits[:start] + digits[start:stop][::-1] + digits[stop:]


def _shift(digits: str, amount: int) -> str:
    amount %= len(digits)
    return digits[-amount:] + digits[:-amount]


def _checksum(digits: str, start: int, stop: int) -> int:
    weighted = sum(index * int(digit) for index, digit in enumerate(digits[start:stop], 1))
    return weighted % len(digits)


def _add(digits: str, index: int, amount: int) -> str:
    digit = (int(digits[index]) + amount) % 10
    return digits[:index] + str(digit) + digits[index + 1:]


@dataclass(frozen=True)
class _Puzzle:
    digits: str
    start: int
    stop: int
    delta: int | None = None


@dataclass
class _DigitState:
    digits: str

    def check_span(self, start: int, stop: int) -> None:
        if not 0 <= start < stop <= len(self.digits):
            raise ToolError("span outside digits")


def _tool_reverse(state: _DigitState, start: int, stop: int) -> str:
    state.check_span(start, stop)
    state.digits = _reverse(state.digits, start, stop)
    return state.digits


def _tool_shift(state: _DigitState, amount: int) -> str:
    state.digits = _shift(state.digits, amount)
    return state.digits


def _tool_sum(state: _DigitState, start: int, stop: int) -> str:
    state.check_span(start, stop)
    return str(_checksum(state.digits, start, stop))


def _tool_add(state: _DigitState, index: int, amount: int) -> str:
    state.check_span(index, index + 1)
    state.digits = _add(state.digits, index, amount)
    return state.digits


_SPAN = (Argument("start", int), Argument("stop", int))
_AMOUNT = Argument("amount", int)


@dataclass(frozen=True)
class SymbolicEnvironment:
    """Use zero-based intervals and arithmetic on episode-local digits."""

    difficulty: str = "mixed"
    expert_styles: ClassVar[tuple[str, ...]] = ("direct", "think", "tools", "retry")

    def __post_init__(self) -> None:
        if self.difficulty not in {"mixed", "easy", "hard"}:
            raise ValueError("Symbolic difficulty must be mixed, easy, or hard")

    def sample(self, rng: Random) -> Task:
        hard = self.difficulty == "hard" or (
            self.difficulty == "mixed" and rng.choice((False, True))
        )
        length = rng.randint(6, 9) if hard else rng.randint(2, 4)
        digits = "".join(str(rng.randrange(10)) for _ in range(length))
        if not hard:
            prompt = f"Reverse {digits}."
            return Task(
                prompt, digits[::-1], _Puzzle(digits, 0, length), content_id("symbolic", prompt), "easy"
            )

        start = rng.randrange(3)
        stop = rng.randint(start + 3, length)
        delta = rng.randint(1, 9)
        reversed_digits = _reverse(digits, start, stop)
        checksum = _checksum(reversed_digits, 0, 3)
        answer = _add(_shift(reversed_digits, checksum), checksum, delta)
        prompt = (
            f"{digits}: REV {start} {stop}, SUM 0 3, SHIFT by SUM right, "
            f"ADD {delta} at SUM. REV/SUM use [start,stop). "
            "SUM is 1/2/3-weighted modulo length; ADD mod 10. Return digits."
        )
        return Task(
            prompt, answer, _Puzzle(digits, start, stop, delta), content_id("symbolic", prompt), "hard"
        )

    def start(self, task: Task, seed: int) -> Sandbox:
        puzzle = self._puzzle(task)
        registry = ToolRegistry(
            [
                Tool("REV", _SPAN, _tool_reverse),
                Tool("SUM", _SPAN, _tool_sum),
                Tool("SHIFT", (_AMOUNT,), _tool_shift),
                Tool("ADD", (Argument("index", int), _AMOUNT), _tool_add),
            ]
        )
        return Sandbox(task, registry, _DigitState(puzzle.digits))

    def expert(self, task: Task, style: str) -> Iterable[ExpertEvent]:
        puzzle = self._puzzle(task)
        calls = [f"REV {puzzle.start} {puzzle.stop}"]
        easy = puzzle.delta is None
        if easy:
            thought = "Read right to left."
        else:
            offset = _checksum(_reverse(puzzle.digits, puzzle.start, puzzle.stop), 0, 3)
            calls.extend(("SUM 0 3", f"SHIFT {offset}", f"ADD {offset} {puzzle.delta}"))
            thought = "Reverse first, then find the offset."
        return expert_steps(task.answer, calls, style, thought, direct=easy)

    @staticmethod
    def _puzzle(task: Task) -> _Puzzle:
        if not isinstance(task.data, _Puzzle):
            raise ValueError("Expected a symbolic task")
        return task.data
