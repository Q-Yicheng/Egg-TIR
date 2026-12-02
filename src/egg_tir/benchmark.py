"""Deterministic content partitions and collision-free benchmark suites."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import accumulate, product
from random import Random
from typing import Literal

from .environments.base import Environment, Episode, ExpertEvent, Task, content_id

Split = Literal["sft", "train", "dev", "test"]
SPLITS: tuple[Split, ...] = ("sft", "train", "dev", "test")
DEFAULT_FRACTIONS = (0.20, 0.50, 0.15, 0.15)
_PARTITION_SPACE = 2**64


def prompt_key(task: Task) -> str:
    """Group identical visible tasks, including variants with different hidden state."""
    return content_id("prompt-v1", " ".join(task.prompt.split()))


@dataclass(frozen=True)
class BenchmarkCase:
    task: Task
    split: Split
    index: int
    scenario: str
    seed: int
    split_seed: int
    suite_seed: int

    @property
    def task_id(self) -> str:
        return self.task.task_id

    @property
    def stratum(self) -> str:
        return self.task.stratum or "unstratified"

    @property
    def signature(self) -> str:
        return content_id(
            "case-v1", self.task_id, prompt_key(self.task), self.stratum, self.split,
            self.scenario, self.index, self.seed, self.split_seed, self.suite_seed,
        )


@dataclass(frozen=True)
class Benchmark:
    """Split one sampling universe by a seeded hash of the visible task."""

    environment: Environment
    seed: int = 0
    fractions: Sequence[float] = DEFAULT_FRACTIONS
    max_attempts: int = 4096
    _cutoffs: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        fractions = tuple(self.fractions)
        if len(fractions) != len(SPLITS) or any(not math.isfinite(f) or f <= 0 for f in fractions):
            raise ValueError("Provide four positive benchmark split fractions")
        if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Benchmark split fractions must sum to one")
        if type(self.seed) is not int:
            raise ValueError("Benchmark split seed must be an integer")
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("Benchmark max_attempts must be a positive integer")
        cutoffs = [int(f * _PARTITION_SPACE) for f in accumulate(fractions[:-1])]
        if not 0 < cutoffs[0] < cutoffs[1] < cutoffs[2] < _PARTITION_SPACE:
            raise ValueError("Benchmark split fractions must have distinct cutoffs")
        object.__setattr__(self, "fractions", fractions)
        object.__setattr__(self, "_cutoffs", tuple(cutoffs))

    def partition(self, task: Task) -> Split:
        return self._partition_key(prompt_key(task))

    def _partition_key(self, key: str) -> Split:
        digest = content_id("partition-v1", self.seed, key)
        bucket = int(digest[:16], 16)
        for split, cutoff in zip(SPLITS, self._cutoffs):
            if bucket < cutoff:
                return split
        return "test"

    def for_split(self, split: Split) -> Environment:
        self._check_split(split)
        return _SplitEnvironment(self, split)

    def sample(self, split: Split, rng: Random, *, stratum: str | None = None) -> Task:
        self._check_split(split)
        return self._pick(split, rng, stratum)

    def suite(
        self,
        split: Split,
        *,
        count: int,
        seed: int = 0,
        strata: Sequence[str] | None = None,
        scenarios: Sequence[str] = ("clean",),
    ) -> tuple[BenchmarkCase, ...]:
        """Build a reproducible suite with distinct prompts and task IDs.

        Explicit strata and scenarios are cycled in Cartesian-product order.
        Scenario labels describe evaluation conditions chosen by the caller.
        """
        self._check_split(split)
        if type(count) is not int or count < 1:
            raise ValueError("Benchmark suite count must be a positive integer")
        if type(seed) is not int:
            raise ValueError("Benchmark suite seed must be an integer")
        self._check_labels(scenarios, "scenarios")
        if strata is not None:
            self._check_labels(strata, "strata")
        schedule = list(product(strata if strata is not None else (None,), scenarios))
        task_rng = Random(seed)
        episode_rng = Random(seed ^ 0x45B49D2B)
        keys: set[str] = set()
        ids: set[str] = set()
        cases = []
        for index in range(count):
            stratum, scenario = schedule[index % len(schedule)]
            task = self._pick(split, task_rng, stratum, keys, ids)
            keys.add(prompt_key(task))
            ids.add(task.task_id)
            episode_seed = episode_rng.randrange(2**63)
            cases.append(BenchmarkCase(task, split, index, scenario, episode_seed, self.seed, seed))
        return tuple(cases)

    def _pick(
        self,
        split: Split,
        rng: Random,
        stratum: str | None,
        exclude_keys: set[str] | None = None,
        exclude_ids: set[str] | None = None,
    ) -> Task:
        stratified_sample = getattr(self.environment, "sample_stratum", None)
        for _ in range(self.max_attempts):
            if stratum is not None and callable(stratified_sample):
                task = stratified_sample(rng, stratum)
            else:
                task = self.environment.sample(rng)
            if stratum is not None and stratum != (task.stratum or "unstratified"):
                continue
            key = prompt_key(task)
            if self._partition_key(key) != split:
                continue
            if not task.task_id:
                task_id = content_id("task-v1", key, task.answer, task.stratum)
                task = replace(task, task_id=task_id)
            if exclude_keys is not None and key in exclude_keys:
                continue
            if exclude_ids is not None and task.task_id in exclude_ids:
                continue
            return task
        label = f" ({stratum})" if stratum is not None else ""
        raise ValueError(
            f"Unable to sample a distinct {split} task{label} after {self.max_attempts} attempts. "
            "Increase the task universe or reduce the requested suite size."
        )

    @staticmethod
    def _check_split(split: str) -> None:
        if split not in SPLITS:
            raise ValueError(f"Invalid benchmark split {split!r}; choose one of {', '.join(SPLITS)}")

    @staticmethod
    def _check_labels(labels: Sequence[str], field_name: str) -> None:
        if not isinstance(labels, Sequence) or isinstance(labels, str) or not labels:
            raise ValueError(f"Benchmark suite {field_name} must contain nonempty labels")
        if any(not isinstance(x, str) or not x for x in labels):
            raise ValueError(f"Benchmark suite {field_name} must contain nonempty labels")
        if len(set(labels)) != len(labels):
            raise ValueError(f"Benchmark suite {field_name} cannot contain duplicates")


@dataclass(frozen=True)
class _SplitEnvironment:
    benchmark: Benchmark
    split: Split

    @property
    def expert_styles(self) -> tuple[str, ...]:
        return getattr(self.benchmark.environment, "expert_styles", ("tools",))

    def sample(self, rng: Random) -> Task:
        return self.benchmark.sample(self.split, rng)

    def sample_stratum(self, rng: Random, stratum: str) -> Task:
        return self.benchmark.sample(self.split, rng, stratum=stratum)

    def start(self, task: Task, seed: int) -> Episode:
        return self.benchmark.environment.start(task, seed)

    def expert(self, task: Task, style: str) -> Iterable[ExpertEvent]:
        return self.benchmark.environment.expert(task, style)
