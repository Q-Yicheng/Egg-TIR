"""Declarative tools and an in-process sandbox for trusted tool handlers."""

from __future__ import annotations

import csv
import re
import shlex
from dataclasses import dataclass
from typing import Callable, Iterable, Literal

from .base import Score, Task, ToolResult

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_FUNCTION_CALL = re.compile(rf"({_NAME.pattern})\s*\((.*)\)", re.DOTALL)


class ToolError(ValueError):
    """A malformed request or domain error that the policy can recover from."""

    def __init__(self, message: str, status: Literal["ERR", "REJ"] = "ERR"):
        super().__init__(message)
        self.status = status


def tool_name(text: str) -> str:
    match = _NAME.match(text.lstrip())
    return match[0].upper() if match else "?"


def parse_call(text: str) -> tuple[str, tuple[str, ...]]:
    """Parse NAME arg ... or NAME(arg, ...) with quoted arguments."""
    text = text.strip()
    match = _FUNCTION_CALL.fullmatch(text)
    try:
        if match:
            name, raw_args = match.groups()
            if not raw_args.strip():
                return name.upper(), ()
            fields = next(csv.reader([raw_args], skipinitialspace=True, strict=True))
            return name.upper(), tuple(field.strip() for field in fields)
        words = shlex.split(text)
    except (ValueError, csv.Error) as error:
        raise ToolError("malformed arguments") from error
    if not words or _NAME.fullmatch(words[0]) is None:
        raise ToolError("expected a tool name")
    return words[0].upper(), tuple(words[1:])


@dataclass(frozen=True)
class Argument:
    name: str
    convert: Callable[[str], object] = str

    def parse(self, value: str) -> object:
        if not value.strip():
            raise ToolError(f"missing {self.name}")
        try:
            return self.convert(value)
        except ToolError:
            raise
        except ValueError as error:
            raise ToolError(f"invalid {self.name}") from error


@dataclass(frozen=True)
class Tool:
    name: str
    arguments: tuple[Argument, ...]
    execute: Callable[..., str]

    def invoke(self, state: object, values: tuple[str, ...]) -> str:
        if len(values) != len(self.arguments):
            expected = ", ".join(argument.name for argument in self.arguments)
            raise ToolError(f"expected {expected or 'no arguments'}")
        arguments = [spec.parse(value) for spec, value in zip(self.arguments, values)]
        return self.execute(state, *arguments)


class ToolRegistry:
    """Dispatches names and typed arguments to registered Python callables."""

    def __init__(self, tools: Iterable[Tool] = ()):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        name = tool.name.upper()
        if _NAME.fullmatch(name) is None:
            raise ValueError(f"Invalid tool name: {tool.name!r}")
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        self._tools[name] = tool

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def execute(self, state: object, text: str) -> ToolResult:
        name = tool_name(text)
        try:
            name, values = parse_call(text)
            tool = self._tools.get(name)
            if tool is None:
                raise ToolError("unknown tool")
            return ToolResult(name, "OK", tool.invoke(state, values))
        except ToolError as error:
            return ToolResult(name, error.status, str(error))


Verifier = Callable[[Task, object, str | None], bool]


class Sandbox:
    """Runs only registered handlers against the episode's private state.

    Registered tool code is trusted Python. A new state object should be
    allocated by the environment for every episode.
    """

    def __init__(
        self,
        task: Task,
        registry: ToolRegistry,
        state: object = None,
        verify: Verifier | None = None,
    ):
        self.task = task
        self.registry = registry
        self.state = state
        self.verify = verify

    def call(self, text: str) -> ToolResult:
        return self.registry.execute(self.state, text)

    def finish(self, answer: str | None) -> Score:
        match = answer == self.task.answer
        success = match and (self.verify is None or self.verify(self.task, self.state, answer))
        return Score(float(success), success)
