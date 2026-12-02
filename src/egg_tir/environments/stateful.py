"""An ordered transaction simulator with a receipt-based verifier."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import ClassVar, Iterable, Literal

from .base import ExpertEvent, Task, content_id, expert_steps
from .tools import Argument, Sandbox, Tool, ToolError, ToolRegistry


@dataclass(frozen=True)
class _Transaction:
    value: str
    receipt: str


@dataclass
class _TransactionState:
    transaction: _Transaction
    phase: Literal["idle", "started", "written", "committed"] = "idle"


def _start(state: _TransactionState) -> str:
    if state.phase != "idle":
        raise ToolError("transaction already started")
    state.phase = "started"
    return "ready"


def _write(state: _TransactionState, value: str) -> str:
    if state.phase != "started":
        raise ToolError("start the transaction before writing")
    if value != state.transaction.value:
        raise ToolError("unexpected value")
    state.phase = "written"
    return "written"


def _commit(state: _TransactionState) -> str:
    if state.phase != "written":
        raise ToolError("write the value before committing")
    state.phase = "committed"
    return state.transaction.receipt


def _committed(_: Task, state: object, __: str | None) -> bool:
    return isinstance(state, _TransactionState) and state.phase == "committed"


@dataclass(frozen=True)
class StatefulEnvironment:
    expert_styles: ClassVar[tuple[str, ...]] = ("think", "tools", "retry")

    def sample(self, rng: Random) -> Task:
        value = str(rng.randrange(10, 100))
        receipt = f"ok{rng.randrange(10, 100)}"
        ticket = f"{rng.getrandbits(24):06x}"
        prompt = f"Job {ticket}: store {value}. START, WRITE, COMMIT, then return the receipt."
        task_id = content_id("stateful", prompt, receipt)
        return Task(prompt, receipt, _Transaction(value, receipt), task_id, "transaction")

    def start(self, task: Task, seed: int) -> Sandbox:
        state = _TransactionState(self._transaction(task))
        registry = ToolRegistry(
            [
                Tool("START", (), _start),
                Tool("WRITE", (Argument("value"),), _write),
                Tool("COMMIT", (), _commit),
            ]
        )
        return Sandbox(task, registry, state, verify=_committed)

    def expert(self, task: Task, style: str) -> Iterable[ExpertEvent]:
        value = self._transaction(task).value
        calls = ("START", f"WRITE {value}", "COMMIT")
        return expert_steps(task.answer, calls, style, "Commit after writing the value.")

    @staticmethod
    def _transaction(task: Task) -> _Transaction:
        if not isinstance(task.data, _Transaction):
            raise ValueError("Expected a stateful task")
        return task.data
