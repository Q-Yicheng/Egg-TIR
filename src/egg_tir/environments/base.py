"""Contracts shared by environments, tool sandboxes, and rollouts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from random import Random
from typing import Iterable, Literal, Protocol

ToolStatus = Literal["OK", "ERR", "TOUT", "REJ"]
ExpertEvent = tuple[Literal["think", "call", "answer"], str]


@dataclass(frozen=True)
class Task:
    prompt: str
    answer: str
    data: object = None
    task_id: str = ""
    stratum: str = ""


def content_id(*parts: object) -> str:
    """Stable 128-bit fingerprint of JSON-compatible content."""
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class ToolResult:
    tool: str
    status: ToolStatus
    text: str


@dataclass(frozen=True)
class Score:
    reward: float
    success: bool


class Episode(Protocol):
    """Mutable interaction state owned by one rollout."""

    def call(self, text: str) -> ToolResult: ...

    def finish(self, answer: str | None) -> Score: ...


class Environment(Protocol):
    """Factory for immutable tasks and isolated episodes."""

    def sample(self, rng: Random) -> Task: ...

    def start(self, task: Task, seed: int) -> Episode: ...

    def expert(self, task: Task, style: str) -> Iterable[ExpertEvent]: ...


def expert_steps(
    answer: str,
    calls: Iterable[str],
    style: str,
    thought: str,
    *,
    direct: bool = False,
) -> Iterable[ExpertEvent]:
    if style not in {"direct", "think", "tools", "retry"}:
        raise ValueError(f"Unknown expert style: {style!r}")
    if style == "think":
        yield "think", thought
    if not (direct and style in {"direct", "think"}):
        for index, call in enumerate(calls):
            if index == 0 and style == "retry":
                yield "call", call
            yield "call", call
    yield "answer", answer
