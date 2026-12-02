"""Memory-bounded training loops over shared rollout and algorithm interfaces."""

from __future__ import annotations

import random
import time
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import torch

from .algorithms import Algorithm, Targets
from .config import RunConfig
from .environments.base import Environment
from .model import Transformer, autocast_context
from .protocol import Protocol
from .rollout import RolloutBatch, RolloutEngine, cat_rollout_batches, recommended_log_prob_atol, score_actions
from .sft import build_demonstration, supervised_loss


def _check_loss(loss: torch.Tensor) -> None:
    if not torch.isfinite(loss.detach()).item():
        raise FloatingPointError("nonfinite training loss")


def _optimizer_step(model: Transformer, optimizer: torch.optim.Optimizer, max_grad_norm: float) -> float:
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return norm.item()


def _generator(model: Transformer, seed: int) -> torch.Generator:
    return torch.Generator(device=next(model.parameters()).device).manual_seed(seed)


def _ranges(size: int, limit: int | None):
    width = limit or size
    for start in range(0, size, width):
        yield slice(start, min(start + width, size))


def _reset_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _runtime_metrics(device: torch.device, started: float) -> dict:
    elapsed = time.perf_counter() - started
    metrics = {"step_seconds": elapsed}
    if device.type == "cuda":
        metrics.update(
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    return metrics


def summarize(batch: RolloutBatch) -> dict:
    trajectories = batch.trajectories
    size = len(trajectories)
    tool_counts: Counter = Counter()
    status_counts: Counter = Counter()
    for item in trajectories:
        tool_counts.update(item.tool_counts)
        status_counts.update(item.status_counts)
    generated = sum(item.generated_tokens for item in trajectories)
    timing = batch.timing
    return {
        "episodes": size,
        "reward": sum(item.reward for item in trajectories) / size,
        "success_rate": sum(item.success for item in trajectories) / size,
        "tool_calls": sum(item.tool_calls for item in trajectories),
        "tool_counts": dict(tool_counts),
        "status_counts": dict(status_counts),
        "failures": status_counts["ERR"],
        "timeouts": status_counts["TOUT"],
        "generated_tokens": generated,
        "input_read_tokens": sum(item.input_read_tokens for item in trajectories),
        "input_reread_tokens": sum(item.input_reread_tokens for item in trajectories),
        "wall_seconds": max(item.wall_seconds for item in trajectories),
        "generation_seconds": timing.generation_seconds,
        "tool_seconds": timing.tool_seconds,
        "verifier_seconds": timing.verifier_seconds,
        "peak_cache_bytes": timing.peak_cache_bytes,
        "cache_capacity": timing.cache_capacity,
        "termination": dict(Counter(item.termination_reason for item in trajectories)),
    }


class SFTTrainer:
    def __init__(self, model: Transformer, environment: Environment, config: RunConfig):
        self.model = model
        self.environment = environment
        self.config = config
        self.device = next(model.parameters()).device
        self.protocol = Protocol.for_vocab_size(model.config.vocab_size)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.sft_learning_rate or config.learning_rate
        )
        self.task_rng = random.Random(config.seed)
        self.expert_rng = random.Random(config.seed ^ 0x5F7)
        self.styles = config.sft_styles or getattr(environment, "expert_styles", ("tools",))
        self.index = 0

    def state_dict(self) -> dict:
        return {
            "optimizer": self.optimizer.state_dict(),
            "task_rng": self.task_rng.getstate(),
            "expert_rng": self.expert_rng.getstate(),
            "index": self.index,
        }

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.task_rng.setstate(state["task_rng"])
        self.expert_rng.setstate(state["expert_rng"])
        self.index = state["index"]

    def step(self) -> dict:
        started = time.perf_counter()
        _reset_memory(self.device)
        demonstrations = []
        styles = Counter()
        for _ in range(self.config.batch_size):
            style = self.styles[self.index % len(self.styles)]
            self.index += 1
            task = self.environment.sample(self.task_rng)
            demonstrations.append(
                build_demonstration(
                    self.environment, task, style, self.expert_rng.randrange(2**63), self.protocol
                )
            )
            styles[style] += 1
        counts = [sum(item.policy_mask) for item in demonstrations]
        action_tokens = sum(counts)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=self.device)
        for rows in _ranges(len(demonstrations), self.config.learner_microbatch_size):
            with autocast_context(self.device, self.config.precision):
                loss = supervised_loss(self.model, demonstrations[rows])
            _check_loss(loss)
            weight = sum(counts[rows]) / action_tokens
            (loss * weight).backward()
            loss_sum += loss.detach() * weight
        norm = _optimizer_step(self.model, self.optimizer, self.config.max_grad_norm)
        return {
            **_runtime_metrics(self.device, started),
            "loss": loss_sum.item(),
            "grad_norm": norm,
            "action_tokens": action_tokens,
            "styles": dict(styles),
        }


def _select(batch: RolloutBatch, targets: Targets, rows: slice) -> tuple[RolloutBatch, Targets]:
    trajectories = batch.trajectories[rows]
    width = max(len(item.token_ids) for item in trajectories)
    selection = (rows, slice(width))
    return replace(
        batch,
        input_ids=batch.input_ids[selection],
        policy_mask=batch.policy_mask[selection],
        old_log_probs=batch.old_log_probs[selection],
        old_values=batch.old_values[selection],
        rewards=batch.rewards[rows],
        group_ids=batch.group_ids[rows],
        action_modes=batch.action_modes[selection],
        trajectories=trajectories,
    ), Targets(
        targets.advantages[selection],
        targets.returns[selection] if targets.returns is not None else None,
    )


class _ReplayDrift(RuntimeError):
    def __init__(self, difference: float, tolerance: float, precision: str):
        super().__init__(
            f"cached and replayed log probabilities differ by {difference:.3g} "
            f"(tolerance {tolerance:.3g} for {precision})"
        )
        self.difference = difference


class Trainer:
    """Collect prompt groups, freeze targets, then accumulate exact microbatch gradients."""

    def __init__(self, model: Transformer, environment: Environment, algorithm: Algorithm, config: RunConfig):
        if config.rollout.greedy:
            raise ValueError("RL training requires stochastic generation")
        if algorithm.requires_value_head and not model.config.value_head:
            raise ValueError("algorithm requires a value head")
        if algorithm.max_update_epochs is not None and config.update_epochs > algorithm.max_update_epochs:
            raise ValueError(f"algorithm allows at most {algorithm.max_update_epochs} update epoch(s)")
        self.model = model
        self.environment = environment
        self.algorithm = algorithm
        self.config = config
        self.device = next(model.parameters()).device
        self.engine = RolloutEngine(model, config=config.rollout, precision=config.precision)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        self.reference = deepcopy(model).eval().requires_grad_(False) if algorithm.requires_reference else None
        self.task_rng = random.Random(config.seed)
        self.environment_rng = random.Random(config.seed ^ 0xE661)
        self.sampling_rng = _generator(model, config.seed ^ 0xA671)

    def state_dict(self) -> dict:
        return {
            "optimizer": self.optimizer.state_dict(),
            "task_rng": self.task_rng.getstate(),
            "environment_rng": self.environment_rng.getstate(),
            "sampling_rng": self.sampling_rng.get_state(),
            "reference": self.reference.state_dict() if self.reference is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.task_rng.setstate(state["task_rng"])
        self.environment_rng.setstate(state["environment_rng"])
        self.sampling_rng.set_state(state["sampling_rng"])
        if self.reference is not None:
            self.reference.load_state_dict(state["reference"])

    def _collect(self, engine: RolloutEngine) -> RolloutBatch:
        config = self.config
        tasks = [
            task
            for task in (self.environment.sample(self.task_rng) for _ in range(config.batch_size))
            for _ in range(config.group_size)
        ]
        groups = [index // config.group_size for index in range(len(tasks))]
        seeds = [self.environment_rng.randrange(2**63) for _ in tasks]
        batches = [
            engine.run(
                self.environment, tasks[rows], seeds=seeds[rows], group_ids=groups[rows],
                generator=self.sampling_rng,
            )
            for rows in _ranges(len(tasks), config.rollout_batch_size)
        ]
        return cat_rollout_batches(batches) if len(batches) > 1 else batches[0]

    def step(self) -> dict:
        config = self.config
        started = time.perf_counter()
        _reset_memory(self.device)
        if config.precision != "bf16" or not config.fp32_fallback or not config.verify_log_probs:
            return self._step(self.engine)

        task_state = self.task_rng.getstate()
        episode_state = self.environment_rng.getstate()
        sampling_state = self.sampling_rng.get_state()
        try:
            return self._step(self.engine)
        except _ReplayDrift as error:
            rejected_difference = error.difference

        retry_started = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        self.task_rng.setstate(task_state)
        self.environment_rng.setstate(episode_state)
        self.sampling_rng.set_state(sampling_state)
        fp32_engine = RolloutEngine(self.model, config=config.rollout, precision="fp32")
        result = self._step(fp32_engine)
        return {
            **result,
            **_runtime_metrics(self.device, started),
            "rejected_bf16_log_prob_error": rejected_difference,
            "precision_retry_overhead_seconds": retry_started - started,
        }

    def _step(self, engine: RolloutEngine) -> dict:
        config = self.config
        started = time.perf_counter()
        batch = self._collect(engine)
        collected = time.perf_counter()
        with torch.no_grad():
            targets = self.algorithm.prepare(batch)

        self.model.train()
        max_error = 0.0
        norm = 0.0
        tolerance = recommended_log_prob_atol(batch.precision, config.rollout.temperature)
        if config.log_prob_atol is not None and batch.precision == config.precision:
            tolerance = config.log_prob_atol
        loss_total = max(1, self.algorithm.loss_normalizer(batch))
        for epoch in range(config.update_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            sums: dict[str, torch.Tensor] = {}
            weights: Counter = Counter()
            for rows in _ranges(len(batch.trajectories), config.learner_microbatch_size):
                micro, fixed = _select(batch, targets, rows)
                current = score_actions(self.model, micro, return_distribution=self.reference is not None)
                reference = None
                if self.reference is not None:
                    with torch.no_grad():
                        reference = score_actions(self.reference, micro, return_distribution=True)
                if epoch == 0:
                    diff = (current.log_probs.detach() - micro.old_log_probs).abs()[micro.policy_mask]
                    if diff.numel():
                        max_error = max(max_error, diff.max().item())
                    if config.verify_log_probs and max_error > tolerance:
                        raise _ReplayDrift(max_error, tolerance, batch.precision)
                loss, details = self.algorithm.loss(micro, current, fixed, reference=reference)
                _check_loss(loss)
                weight = self.algorithm.loss_normalizer(micro)
                (loss * (weight / loss_total)).backward()
                for name, value in {**details, "loss": loss.detach()}.items():
                    metric_weight = weight if name == "loss" else self.algorithm.metric_normalizer(name, micro)
                    weighted = value * metric_weight
                    sums[name] = sums[name] + weighted if name in sums else weighted
                    weights[name] += metric_weight
            norm = _optimizer_step(self.model, self.optimizer, config.max_grad_norm)

        group_rewards = (
            [item.reward for item in batch.trajectories[index:index + config.group_size]]
            for index in range(0, len(batch.trajectories), config.group_size)
        )
        return {
            **summarize(batch),
            **{name: (value / max(1, weights[name])).item() for name, value in sums.items()},
            **_runtime_metrics(self.device, started),
            "rollout_seconds": collected - started,
            "learner_seconds": time.perf_counter() - collected,
            "groups_with_reward_variation": sum(max(group) > min(group) for group in group_rewards),
            "grad_norm": norm,
            "precision": batch.precision,
            "old_log_prob_max_abs_error": max_error,
        }


def evaluate(model: Transformer, environment: Environment, config: RunConfig) -> RolloutBatch:
    cases = None
    if config.benchmark_seed is None:
        task_rng = random.Random(config.eval_seed)
        episode_rng = random.Random(config.eval_seed ^ 0xE661)
        tasks = [environment.sample(task_rng) for _ in range(config.eval_episodes)]
        seeds = [episode_rng.randrange(2**63) for _ in tasks]
    else:
        from .benchmark import Benchmark

        cases = Benchmark(environment, seed=config.benchmark_seed).suite(
            config.eval_split, count=config.eval_episodes, seed=config.eval_seed, strata=config.eval_strata
        )
        tasks = [case.task for case in cases]
        seeds = [case.seed for case in cases]

    engine = RolloutEngine(model, config=replace(config.rollout, greedy=True), precision=config.precision)
    generator = _generator(model, config.eval_seed)
    batches = [
        engine.run(
            environment, tasks[rows], seeds=seeds[rows],
            group_ids=list(range(rows.start, rows.stop)), generator=generator,
        )
        for rows in _ranges(len(tasks), config.eval_batch_size)
    ]
    batch = cat_rollout_batches(batches) if len(batches) > 1 else batches[0]
    if cases is not None:
        batch = replace(
            batch, trajectories=tuple(
                replace(trajectory, case_signature=case.signature)
                for trajectory, case in zip(batch.trajectories, cases)
            ),
        )
    return batch
