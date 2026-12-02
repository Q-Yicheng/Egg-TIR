"""Implement the standard algorithm interface and register a fixed baseline.

From the repository root, run:
    python -m egg_tir train --plugin examples.custom_algorithm --algorithm fixed-baseline
"""

from dataclasses import dataclass

from egg_tir.algorithms import Algorithm, Targets, register_algorithm


@dataclass(frozen=True)
class FixedBaseline(Algorithm):
    baseline: float = 0.25
    max_update_epochs = 1

    def prepare(self, batch) -> Targets:
        advantages = (batch.rewards.detach() - self.baseline)[:, None].expand_as(batch.policy_mask)
        return Targets(advantages.masked_fill(~batch.policy_mask, 0))

    def loss(self, batch, current, targets, reference=None):
        action_log_probs = current.log_probs.masked_fill(~batch.policy_mask, 0)
        loss = -(action_log_probs * targets.advantages).sum(dim=-1).mean()
        return loss, {"policy_loss": loss.detach()}


register_algorithm("fixed-baseline", FixedBaseline)
