"""A task and typed tool registered without changing the engine.

From the repository root, run:
    python -m egg_tir sft --plugin examples.custom_environment --env word-length
"""

from collections.abc import Iterable
from random import Random

from egg_tir.environments import Argument, ExpertEvent, Sandbox, Task, Tool, ToolRegistry
from egg_tir.environments import register_environment


class WordLength:
    expert_styles = ("tools", "think", "retry")

    def __init__(self) -> None:
        count = Tool("COUNT", (Argument("word"),), lambda _state, word: str(len(word)))
        self.tools = ToolRegistry([count])

    def sample(self, rng: Random) -> Task:
        word = rng.choice(("kite", "brass", "ribbon", "compass"))
        return Task(
            prompt=f"How many letters are in {word}? Tool: COUNT word.",
            answer=str(len(word)),
            data=word,
        )

    def start(self, task: Task, seed: int) -> Sandbox:
        return Sandbox(task, self.tools, state={})

    def expert(self, task: Task, style: str) -> Iterable[ExpertEvent]:
        if style == "think":
            yield "think", "Count the letters."
        call = f"COUNT {task.data}"
        if style == "retry":
            yield "call", call
        yield "call", call
        yield "answer", task.answer


register_environment("word-length", WordLength)
