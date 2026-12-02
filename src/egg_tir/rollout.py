"""Batched agentic generation, environment injection, and differentiable replay."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import time
from typing import Sequence, TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import Transformer, autocast_context
from .protocol import Parser, Protocol, Token

if TYPE_CHECKING:
    from .environments.base import Environment, Episode, Score, Task


@dataclass(frozen=True)
class RolloutConfig:
    max_new_tokens: int = 96
    max_turns: int = 8
    max_observation_tokens: int = 96
    temperature: float = 1.0
    greedy: bool = False
    max_payload_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1 or self.max_turns < 1:
            raise ValueError("Generation and turn limits must be positive")
        if self.max_observation_tokens < 6:
            raise ValueError("Observation limit must fit both markers and the status")
        if not math.isfinite(self.temperature) or self.temperature < 1e-6:
            raise ValueError("Temperature must be finite and at least 1e-6")
        if self.max_payload_tokens is not None and self.max_payload_tokens < 1:
            raise ValueError("Payload limit must be positive when set")


@dataclass(frozen=True)
class ToolCall:
    tool: str
    status: str
    request: str
    response: str
    wall_seconds: float


@dataclass(frozen=True)
class Trajectory:
    seed: int
    token_ids: tuple[int, ...]
    reward: float
    success: bool
    answer: str | None
    tools: tuple[ToolCall, ...]
    generated_tokens: int
    input_read_tokens: int
    input_reread_tokens: int
    wall_seconds: float
    termination_reason: str
    task_id: str | None = None
    stratum: str | None = None
    case_signature: str | None = None

    @property
    def tool_calls(self) -> int:
        return len(self.tools)

    @property
    def tool_counts(self) -> dict[str, int]:
        return dict(Counter(call.tool for call in self.tools))

    @property
    def status_counts(self) -> dict[str, int]:
        return dict(Counter(call.status for call in self.tools))

    @property
    def failures(self) -> int:
        return self.status_counts.get("ERR", 0)

    @property
    def timeouts(self) -> int:
        return self.status_counts.get("TOUT", 0)


@dataclass(frozen=True)
class RolloutTiming:
    wall_seconds: float = 0.0
    generation_seconds: float = 0.0
    tool_seconds: float = 0.0
    verifier_seconds: float = 0.0
    peak_cache_bytes: int = 0
    cache_capacity: int = 0


@dataclass(frozen=True)
class RolloutBatch:
    input_ids: Tensor
    policy_mask: Tensor
    old_log_probs: Tensor
    old_values: Tensor
    rewards: Tensor
    group_ids: Tensor
    action_modes: Tensor
    trajectories: tuple[Trajectory, ...]
    temperature: float = 1.0
    greedy: bool = False
    action_support: Tensor | None = None
    precision: str = "fp32"
    timing: RolloutTiming = field(default_factory=RolloutTiming)


@dataclass(frozen=True)
class ActionScores:
    log_probs: Tensor
    entropy: Tensor
    values: Tensor
    distribution: Tensor | None = None


@dataclass
class _Row:
    episode: Episode
    parser: Parser
    tokens: list[int]
    modes: list[int]
    log_probs: list[float]
    values: list[float]
    tools: list[ToolCall] = field(default_factory=list)
    generated: int = 0
    answer: str | None = None
    termination_reason: str | None = None
    score: Score | None = None
    wall_seconds: float = 0.0


def _pad(rows: Sequence[Sequence], fill: int | float, dtype: torch.dtype, device: torch.device) -> Tensor:
    width = max(map(len, rows))
    padded = [list(row) + [fill] * (width - len(row)) for row in rows]
    return torch.tensor(padded, dtype=dtype, device=device)


def _action_support(protocol: Protocol, device: torch.device) -> Tensor:
    allowed_actions = protocol.allowed_actions
    if any(not actions for actions in allowed_actions):
        raise ValueError("Every protocol mode must have a valid action")
    support = torch.zeros(len(allowed_actions), protocol.vocabulary.size, dtype=torch.bool)
    for mode, action_ids in enumerate(allowed_actions):
        support[mode, list(action_ids)] = True
    return support.to(device=device)


def _log_distribution(logits: Tensor, support: Tensor, modes: Tensor, temperature: float) -> Tensor:
    logits = logits.float() / temperature
    masked = logits.masked_fill(~support[modes], torch.finfo(logits.dtype).min)
    return F.log_softmax(masked, dim=-1)


def recommended_log_prob_atol(precision: str, temperature: float = 1.0) -> float:
    """Guard cache/replay agreement across full and incremental attention kernels.

    BF16 attention can differ across these shapes even with FP32 output heads.
    The BF16 bound covers the measured L40S warm-start pilot and is scaled for
    the extra amplification of logit differences at lower sampling temperatures.
    """
    return {"fp32": 2e-4, "bf16": 8e-2}[precision] / min(1.0, temperature)


def cat_rollout_batches(batches: Sequence[RolloutBatch]) -> RolloutBatch:
    """Join rollout microbatches in generation order and pad on the right."""
    if not batches:
        raise ValueError("At least one rollout batch is required")
    first = batches[0]
    if len(batches) == 1:
        return first
    support = first.action_support
    for batch in batches[1:]:
        if (batch.temperature, batch.greedy, batch.precision) != (first.temperature, first.greedy, first.precision):
            raise ValueError("Rollout batches must share temperature, sampling mode, and precision")
        shared = batch.action_support is support or (
            support is not None and batch.action_support is not None and torch.equal(batch.action_support, support)
        )
        if not shared:
            raise ValueError("Rollout batches must share the same protocol action support")
    width = max(batch.input_ids.shape[1] for batch in batches)

    def join(name: str, fill: int | float = 0) -> Tensor:
        tensors = [getattr(batch, name) for batch in batches]
        if tensors[0].ndim == 2:
            tensors = [F.pad(tensor, (0, width - tensor.shape[1]), value=fill) for tensor in tensors]
        return torch.cat(tensors)

    timing = RolloutTiming(
        wall_seconds=sum(batch.timing.wall_seconds for batch in batches),
        generation_seconds=sum(batch.timing.generation_seconds for batch in batches),
        tool_seconds=sum(batch.timing.tool_seconds for batch in batches),
        verifier_seconds=sum(batch.timing.verifier_seconds for batch in batches),
        peak_cache_bytes=max(batch.timing.peak_cache_bytes for batch in batches),
        cache_capacity=max(batch.timing.cache_capacity for batch in batches),
    )
    return RolloutBatch(
        input_ids=join("input_ids", Token.PAD),
        policy_mask=join("policy_mask"),
        old_log_probs=join("old_log_probs"),
        old_values=join("old_values"),
        rewards=join("rewards"),
        group_ids=join("group_ids"),
        action_modes=join("action_modes", -1),
        trajectories=tuple(row for batch in batches for row in batch.trajectories),
        temperature=first.temperature,
        greedy=first.greedy,
        action_support=support,
        precision=first.precision,
        timing=timing,
    )


def score_actions(
    model: Transformer,
    batch: RolloutBatch,
    *,
    return_distribution: bool = False,
    precision: str | None = None,
) -> ActionScores:
    """Recompute probabilities on the same support and temperature used at sampling.

    Entries are aligned to the token being acted on. The value for action at
    position `t` is the critic prediction from the prefix ending at `t-1`.
    """
    with autocast_context(batch.input_ids.device, batch.precision if precision is None else precision):
        output = model(batch.input_ids)
    support = batch.action_support
    if support is None:
        support = _action_support(Protocol.for_vocab_size(model.config.vocab_size), batch.input_ids.device)
    logp = _log_distribution(output.logits[:, :-1], support, batch.action_modes[:, 1:].clamp_min(0), batch.temperature)
    selected = logp.gather(-1, batch.input_ids[:, 1:, None]).squeeze(-1)
    entropy = -(logp.exp() * logp).sum(dim=-1)
    mask = batch.policy_mask

    def align(values: Tensor) -> Tensor:
        return F.pad(values, (1, 0)).masked_fill(~mask, 0.0)

    distribution = F.pad(logp, (0, 0, 1, 0)) if return_distribution else None
    return ActionScores(align(selected), align(entropy), align(output.values[:, :-1].float()), distribution)


class RolloutEngine:
    """Prefill prompts once, then batch new actions and tool observations by row."""

    def __init__(
        self,
        model: Transformer,
        config: RolloutConfig = RolloutConfig(),
        protocol: Protocol | None = None,
        *,
        precision: str = "fp32",
    ) -> None:
        protocol = Protocol.for_vocab_size(model.config.vocab_size) if protocol is None else protocol
        if model.config.vocab_size != protocol.vocabulary.size:
            raise ValueError("Model and protocol vocabulary sizes must match")
        self.model = model
        self.config = config
        self.protocol = protocol
        self.precision = precision

    @torch.no_grad()
    def run(
        self,
        environment: Environment,
        tasks: Sequence[Task],
        *,
        seeds: Sequence[int],
        group_ids: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> RolloutBatch:
        """Run independently seeded tool sessions with a shared sampling generator."""
        batch_size = len(tasks)
        if not batch_size or len(seeds) != batch_size:
            raise ValueError("Provide at least one task and one seed per task")
        if group_ids is None:
            group_ids = list(range(batch_size))
        if len(group_ids) != batch_size:
            raise ValueError("Provide one group ID per task")
        was_training = self.model.training
        self.model.eval()
        try:
            device = next(self.model.parameters()).device
            with autocast_context(device, self.precision):
                return self._run(environment, tasks, seeds, group_ids, generator)
        finally:
            self.model.train(was_training)

    def _run(
        self,
        environment: Environment,
        tasks: Sequence[Task],
        seeds: Sequence[int],
        group_ids: Sequence[int],
        generator: torch.Generator | None,
    ) -> RolloutBatch:
        start = time.perf_counter()
        config = self.config
        context_limit = self.model.config.max_seq_len
        device = next(self.model.parameters()).device
        support = _action_support(self.protocol, device)
        if generator is None and device.type in ("cpu", "cuda"):
            generator = torch.Generator(device=device).manual_seed(int(seeds[0]) % (2**64))

        def cache_chunk(chunks: Sequence[list[int]], rows: list[int], lengths: list[int]) -> tuple[Tensor, Tensor]:
            ids = _pad(chunks, Token.PAD, torch.long, device)
            output = self.model.forward_cached(ids, cache, rows=rows, lengths=lengths)
            index = torch.arange(len(rows), device=device)
            last = ids.new_tensor(lengths) - 1
            return output.logits[index, last], output.values[index, last]

        def cache_append(chunks: Sequence[list[int]], rows: list[int]) -> tuple[Tensor, Tensor]:
            lengths = [len(chunk) for chunk in chunks]
            # Keep ordinary decoding on its one-token path when rare long OBS chunks
            # would otherwise dominate the padded batch width.
            if min(lengths) == 1 and max(lengths) * len(lengths) > 2 * sum(lengths):
                groups = ([i for i, length in enumerate(lengths) if length == 1],
                          [i for i, length in enumerate(lengths) if length > 1])
                parts = [cache_chunk([chunks[i] for i in group], [rows[i] for i in group],
                                     [lengths[i] for i in group]) for group in groups]
                original_order = [0] * len(rows)
                for new_index, original_index in enumerate(groups[0] + groups[1]):
                    original_order[original_index] = new_index
                logits, values = zip(*parts)
                return torch.cat(logits)[original_order], torch.cat(values)[original_order]
            return cache_chunk(chunks, rows, lengths)

        rows = []
        for task, seed in zip(tasks, seeds):
            tokens = self.protocol.prompt(task.prompt)
            if len(tokens) >= context_limit:
                raise ValueError("Prompt must leave at least one token of model context")
            length = len(tokens)
            row = _Row(environment.start(task, int(seed)), self.protocol.new_parser(), tokens,
                       [-1] * length, [0.0] * length, [0.0] * length)
            rows.append(row)

        observation_bound = min(config.max_turns, config.max_new_tokens // 2) * config.max_observation_tokens
        capacity = min(context_limit, max(len(row.tokens) for row in rows) + config.max_new_tokens + observation_bound)
        cache_dtype = torch.bfloat16 if self.precision == "bf16" else None
        generation_started = time.perf_counter()
        cache = self.model.new_cache(len(rows), capacity=capacity, dtype=cache_dtype)
        active = list(range(len(rows)))
        logits, values = cache_append([row.tokens for row in rows], active)
        generation_seconds = 0.0
        verifier_seconds = 0.0
        while active:
            modes = [rows[index].parser.action_mode(config.max_payload_tokens) for index in active]
            mode_ids = torch.tensor(modes, device=device)
            logp = _log_distribution(logits, support, mode_ids, config.temperature)
            if config.greedy:
                tokens = logp.argmax(dim=-1)
            else:
                tokens = torch.multinomial(logp.exp(), num_samples=1, generator=generator).squeeze(-1)
            selected_logp = logp.gather(-1, tokens[:, None]).squeeze(-1)
            sampled = torch.stack((tokens.to(logp.dtype), selected_logp, values.float()), dim=-1).tolist()
            generation_seconds += time.perf_counter() - generation_started

            next_active, write_rows, chunks, next_positions = [], [], [], []
            for index, mode, (token, old_logp, old_value) in zip(active, modes, sampled):
                row = rows[index]
                chunk = self._advance(row, int(token), mode, old_logp, old_value, context_limit)
                if row.termination_reason is None:
                    next_active.append(index)
                    next_positions.append(len(write_rows))
                if row.termination_reason is None or len(chunk) > 1:
                    write_rows.append(index)
                    chunks.append(chunk)

            completed = []
            for index in active:
                row = rows[index]
                if row.termination_reason is not None:
                    verifier_started = time.perf_counter()
                    row.score = row.episode.finish(row.answer)
                    verifier_seconds += time.perf_counter() - verifier_started
                    completed.append(row)
            generation_started = time.perf_counter()
            if write_rows:
                logits, values = cache_append(chunks, write_rows)
                if next_positions and len(next_positions) != len(write_rows):
                    logits, values = logits[next_positions], values[next_positions]
                if not next_active:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    generation_seconds += time.perf_counter() - generation_started
            for row in completed:
                row.wall_seconds = time.perf_counter() - start
            active = next_active

        trajectories = tuple(self._finish(row, task, int(seed)) for row, task, seed in zip(rows, tasks, seeds))
        action_modes = _pad([row.modes for row in rows], -1, torch.long, device)
        timing = RolloutTiming(
            wall_seconds=time.perf_counter() - start,
            generation_seconds=generation_seconds,
            tool_seconds=sum(tool.wall_seconds for trajectory in trajectories for tool in trajectory.tools),
            verifier_seconds=verifier_seconds,
            peak_cache_bytes=cache.allocated_bytes,
            cache_capacity=cache.capacity,
        )
        return RolloutBatch(
            input_ids=_pad([row.tokens for row in rows], Token.PAD, torch.long, device),
            policy_mask=action_modes >= 0,
            old_log_probs=_pad([row.log_probs for row in rows], 0.0, torch.float32, device),
            old_values=_pad([row.values for row in rows], 0.0, torch.float32, device),
            rewards=torch.tensor([item.reward for item in trajectories], dtype=torch.float32, device=device),
            group_ids=torch.tensor(group_ids, dtype=torch.long, device=device),
            action_modes=action_modes,
            trajectories=trajectories,
            temperature=config.temperature,
            greedy=config.greedy,
            action_support=support,
            precision=self.precision,
            timing=timing,
        )

    def _advance(self, row: _Row, token: int, mode: int, logp: float, value: float, context_limit: int) -> list[int]:
        row.tokens.append(token)
        row.modes.append(mode)
        row.log_probs.append(logp)
        row.values.append(value)
        row.generated += 1
        event = row.parser.push(token)
        chunk = [token]
        if event is not None and event.kind == "call":
            started = time.perf_counter()
            result = row.episode.call(event.text)
            row.tools.append(ToolCall(result.tool, result.status, event.text, result.text, time.perf_counter() - started))
            capacity = min(context_limit - len(row.tokens), self.config.max_observation_tokens)
            minimum = len(self.protocol.observation(result.status, ""))
            if capacity < minimum:
                row.termination_reason = "context_limit"
                return chunk
            observation = self.protocol.observation(result.status, result.text)
            if len(observation) > capacity:
                observation = [*observation[:capacity - 1], Token.OBS_END]
            chunk.extend(observation)
            row.tokens.extend(observation)
            row.modes.extend([-1] * len(observation))
            row.log_probs.extend([0.0] * len(observation))
            row.values.extend([0.0] * len(observation))

        if event is not None and event.kind in ("answer", "eos"):
            row.answer = event.text if event.kind == "answer" else None
            row.termination_reason = event.kind
        elif len(row.tools) >= self.config.max_turns:
            row.termination_reason = "turn_limit"
        elif len(row.tokens) >= context_limit:
            row.termination_reason = "context_limit"
        elif row.generated >= self.config.max_new_tokens:
            row.termination_reason = "generation_limit"
        return chunk

    @staticmethod
    def _finish(row: _Row, task: Task, seed: int) -> Trajectory:
        assert row.termination_reason is not None and row.score is not None
        return Trajectory(
            seed=seed,
            token_ids=tuple(row.tokens),
            reward=float(row.score.reward),
            success=bool(row.score.success),
            answer=row.answer,
            tools=tuple(row.tools),
            generated_tokens=row.generated,
            input_read_tokens=len(row.tokens) - row.generated,
            input_reread_tokens=0,
            wall_seconds=row.wall_seconds,
            termination_reason=row.termination_reason,
            task_id=getattr(task, "task_id", None),
            stratum=getattr(task, "stratum", None),
        )
