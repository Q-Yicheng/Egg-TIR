"""Policy-gradient objectives over the sampled actions in a rollout batch."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .rollout import ActionScores, RolloutBatch


@dataclass(frozen=True)
class Targets:
    """Fixed training targets aligned to emitted tokens in the batch."""

    advantages: Tensor
    returns: Tensor | None = None


class Algorithm(ABC):
    """An objective with targets prepared once for each sampled batch."""

    requires_reference: bool = False
    requires_value_head: bool = False
    max_update_epochs: int | None = None

    def loss_normalizer(self, batch: RolloutBatch) -> int:
        """Return the additive denominator used by the loss for microbatching."""
        return batch.input_ids.size(0)

    def metric_normalizer(self, name: str, batch: RolloutBatch) -> int:
        if name in {"policy_loss", "value_loss", "reference_kl"}:
            return self.loss_normalizer(batch)
        return sum(item.generated_tokens for item in batch.trajectories)

    @abstractmethod
    def prepare(self, batch: RolloutBatch) -> Targets:
        """Build detached targets from the original rollout."""

    @abstractmethod
    def loss(
        self,
        batch: RolloutBatch,
        current: ActionScores,
        targets: Targets,
        reference: ActionScores | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Return a differentiable scalar and detached scalar metrics."""


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def _response_mean(values: Tensor, mask: Tensor) -> Tensor:
    lengths = mask.sum(dim=-1)
    per_response = values.masked_fill(~mask, 0).sum(dim=-1) / lengths.clamp_min(1)
    return _masked_mean(per_response, lengths > 0)


def _action_targets(rewards: Tensor, mask: Tensor) -> Targets:
    advantages = rewards[:, None].expand_as(mask).masked_fill(~mask, 0)
    return Targets(advantages)


def _group_statistics(rewards: Tensor, group_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    groups, inverse, counts = torch.unique(group_ids, return_inverse=True, return_counts=True)
    totals = rewards.new_zeros(groups.numel()).scatter_add_(0, inverse, rewards)
    return inverse, counts, totals


def _check_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _check_nonnegative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _check_clip_ratio(value: float) -> None:
    if not 0 < value < 1:
        raise ValueError("clip_ratio must be between zero and one")


class Reinforce(Algorithm):
    """Monte Carlo policy gradient using each trajectory's terminal reward."""

    max_update_epochs = 1

    def prepare(self, batch: RolloutBatch) -> Targets:
        return _action_targets(batch.rewards.detach().float(), batch.policy_mask.bool())

    def loss(self, batch, current, targets, reference=None):
        mask = batch.policy_mask.bool()
        log_probs = current.log_probs.float().masked_fill(~mask, 0)
        loss = -(log_probs * targets.advantages).sum() / max(1, mask.size(0))
        return loss, _metrics(loss, current, targets, mask)


class RLOO(Reinforce):
    """REINFORCE with a same-task leave-one-out baseline per episode."""

    def prepare(self, batch: RolloutBatch) -> Targets:
        rewards = batch.rewards.detach().float()
        inverse, counts, totals = _group_statistics(rewards, batch.group_ids)
        counts = counts[inverse]
        sums_of_peers = totals[inverse] - rewards
        baseline = torch.where(counts > 1, sums_of_peers / (counts - 1).clamp_min(1), 0)
        return _action_targets(rewards - baseline, batch.policy_mask.bool())


def _metrics(policy_loss: Tensor, scores: ActionScores, targets: Targets, mask: Tensor) -> dict[str, Tensor]:
    return {
        "policy_loss": policy_loss.detach(),
        "entropy": _masked_mean(scores.entropy.detach().float(), mask),
        "advantage_mean": _masked_mean(targets.advantages.detach(), mask),
    }


def _clipped_objective(
    batch: RolloutBatch,
    current: ActionScores,
    targets: Targets,
    mask: Tensor,
    clip_ratio: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    log_ratio = current.log_probs.float().masked_fill(~mask, 0)
    log_ratio = log_ratio - batch.old_log_probs.detach().float().masked_fill(~mask, 0)
    # Bound the exponential for extreme policy changes while keeping normal ratios exact.
    stable_log_ratio = log_ratio.clamp(min=-30, max=30)
    ratio = stable_log_ratio.exp()
    clipped_ratio = ratio.clamp(1 - clip_ratio, 1 + clip_ratio)
    objective = torch.minimum(ratio * targets.advantages, clipped_ratio * targets.advantages)
    diagnostics = {
        "ratio_mean": _masked_mean(ratio.detach(), mask),
        "clip_fraction": _masked_mean((ratio != clipped_ratio).float(), mask),
        "approx_kl": _masked_mean(torch.expm1(stable_log_ratio.detach()) - stable_log_ratio.detach(), mask),
    }
    return objective, diagnostics


def _reference_kl(scores: ActionScores, reference: ActionScores | None, mask: Tensor) -> Tensor:
    if scores.distribution is None or reference is None or reference.distribution is None:
        raise ValueError("GRPO with kl_coef > 0 requires current and reference action distributions")
    logp = scores.distribution[mask].float()
    ref_logp = reference.distribution.detach()[mask].float()
    probabilities = logp.exp()
    # A categorical term with zero policy mass contributes zero.
    zero_mass = probabilities == 0
    difference = logp.masked_fill(zero_mass, 0) - ref_logp.masked_fill(zero_mass, 0)
    kl = probabilities.mul(difference).sum(dim=-1)
    return kl.new_zeros(mask.shape).masked_scatter(mask, kl)


@dataclass(frozen=True)
class GRPO(Algorithm):
    """Group-normalized response rewards and a token-level clipped objective."""

    clip_ratio: float = 0.2
    kl_coef: float = 0.0
    eps: float = 1e-6

    def __post_init__(self) -> None:
        _check_clip_ratio(self.clip_ratio)
        _check_nonnegative("kl_coef", self.kl_coef)
        _check_positive("eps", self.eps)

    @property
    def requires_reference(self) -> bool:
        return self.kl_coef > 0

    def loss_normalizer(self, batch: RolloutBatch) -> int:
        return sum(item.generated_tokens > 0 for item in batch.trajectories)

    def prepare(self, batch: RolloutBatch) -> Targets:
        rewards = batch.rewards.detach().float()
        inverse, counts, totals = _group_statistics(rewards, batch.group_ids)
        centered = rewards - (totals / counts)[inverse]
        squares = totals.new_zeros(totals.shape).scatter_add_(0, inverse, centered.square())
        deviations = (squares / counts).sqrt()
        advantages = centered / deviations[inverse].clamp_min(self.eps)
        return _action_targets(advantages, batch.policy_mask.bool())

    def loss(self, batch, current, targets, reference=None):
        mask = batch.policy_mask.bool()
        objective, diagnostics = _clipped_objective(batch, current, targets, mask, self.clip_ratio)
        policy_loss = -_response_mean(objective, mask)
        loss = policy_loss
        if self.requires_reference:
            kl = _response_mean(_reference_kl(current, reference, mask), mask)
            loss = loss + self.kl_coef * kl
            diagnostics["reference_kl"] = kl.detach()
        return loss, _metrics(policy_loss, current, targets, mask) | diagnostics


def _gae(rewards: Tensor, values: Tensor, mask: Tensor, gamma: float, lam: float) -> Tensor:
    """Assign the terminal reward to the last action and skip observation positions."""
    next_value = torch.zeros_like(rewards)
    next_advantage = torch.zeros_like(rewards)
    pending_terminal = torch.ones_like(rewards, dtype=torch.bool)
    advantages = torch.zeros_like(values)
    for index in range(mask.size(1) - 1, -1, -1):
        action = mask[:, index]
        value = values[:, index]
        immediate_reward = torch.where(pending_terminal, rewards, 0)
        delta = immediate_reward + gamma * next_value - value
        advantage = delta + gamma * lam * next_advantage
        advantages[:, index] = torch.where(action, advantage, 0)
        next_value = torch.where(action, value, next_value)
        next_advantage = torch.where(action, advantage, next_advantage)
        pending_terminal = pending_terminal & ~action
    return advantages


@dataclass(frozen=True)
class PPO(Algorithm):
    """Clipped actor–critic objective with action-level GAE or Monte Carlo returns."""

    requires_value_head = True

    clip_ratio: float = 0.2
    value_clip: float | None = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    gamma: float = 0.99
    gae_lambda: float = 0.95
    advantage_mode: str = "gae"
    normalize_advantages: bool = True

    def loss_normalizer(self, batch: RolloutBatch) -> int:
        return sum(item.generated_tokens for item in batch.trajectories)

    def __post_init__(self) -> None:
        _check_clip_ratio(self.clip_ratio)
        if self.value_clip is not None:
            _check_positive("value_clip", self.value_clip)
        _check_nonnegative("value_coef", self.value_coef)
        _check_nonnegative("entropy_coef", self.entropy_coef)
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must lie in [0, 1]")
        if self.advantage_mode not in {"gae", "trajectory"}:
            raise ValueError("advantage_mode must be 'gae' or 'trajectory'")

    def prepare(self, batch: RolloutBatch) -> Targets:
        mask = batch.policy_mask.bool()
        rewards = batch.rewards.detach().float()
        values = batch.old_values.detach().float().masked_fill(~mask, 0)
        if self.advantage_mode == "gae":
            advantages = _gae(rewards, values, mask, self.gamma, self.gae_lambda)
            returns = advantages + values
        else:
            following_actions = mask.flip(1).cumsum(1).flip(1) - 1
            discounts = self.gamma ** following_actions.clamp_min(0)
            returns = (rewards[:, None] * discounts).masked_fill(~mask, 0)
            advantages = returns - values

        if self.normalize_advantages:
            centered = (advantages - _masked_mean(advantages, mask)).masked_fill(~mask, 0)
            std = _masked_mean(centered.square(), mask).sqrt().clamp_min(1e-6)
            advantages = torch.where(mask.sum() > 1, centered / std, advantages)
        return Targets(advantages, returns)

    def loss(self, batch, current, targets, reference=None):
        if targets.returns is None:
            raise ValueError("PPO requires value targets")
        mask = batch.policy_mask.bool()
        objective, diagnostics = _clipped_objective(batch, current, targets, mask, self.clip_ratio)
        policy_loss = -_masked_mean(objective, mask)
        values = current.values.float().masked_fill(~mask, 0)
        value_error = (values - targets.returns).square()
        if self.value_clip is not None:
            old_values = batch.old_values.detach().float().masked_fill(~mask, 0)
            clipped_values = old_values + (values - old_values).clamp(-self.value_clip, self.value_clip)
            value_error = torch.maximum(value_error, (clipped_values - targets.returns).square())
        value_loss = 0.5 * _masked_mean(value_error, mask)
        entropy = _masked_mean(current.entropy.float(), mask)
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
        diagnostics["value_loss"] = value_loss.detach()
        return loss, _metrics(policy_loss, current, targets, mask) | diagnostics


AlgorithmFactory = Callable[..., Algorithm]
_ALGORITHMS: dict[str, AlgorithmFactory] = {}


def register_algorithm(name: str, factory: AlgorithmFactory) -> None:
    """Register a named factory accepting the options supplied to make_algorithm."""
    if not name or name != name.strip():
        raise ValueError("algorithm names must be nonempty without surrounding whitespace")
    if name in _ALGORITHMS:
        raise ValueError(f"algorithm already registered: {name}")
    _ALGORITHMS[name] = factory


def algorithm_names() -> tuple[str, ...]:
    return tuple(sorted(_ALGORITHMS))


def make_algorithm(name: str, **options: Any) -> Algorithm:
    try:
        factory = _ALGORITHMS[name]
    except KeyError as error:
        raise ValueError(f"unknown algorithm {name!r}, choose from {', '.join(algorithm_names())}") from error
    return factory(**options)


register_algorithm("reinforce", Reinforce)
register_algorithm("rloo", RLOO)
register_algorithm("grpo", GRPO)
register_algorithm("ppo", PPO)
