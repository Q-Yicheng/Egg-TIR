import math
from dataclasses import replace

import pytest
import torch

from egg_tir.algorithms import GRPO, PPO, RLOO, Reinforce, Targets, make_algorithm, register_algorithm
from egg_tir.rollout import ActionScores, RolloutBatch


def batch_for(mask, rewards, groups, *, old_values=None):
    policy_mask = torch.tensor(mask, dtype=torch.bool)
    return RolloutBatch(
        input_ids=torch.zeros_like(policy_mask, dtype=torch.long),
        policy_mask=policy_mask,
        rewards=torch.tensor(rewards, dtype=torch.float32),
        group_ids=torch.tensor(groups, dtype=torch.long),
        old_log_probs=torch.full(policy_mask.shape, -2.0),
        old_values=torch.zeros(policy_mask.shape) if old_values is None else torch.tensor(old_values),
        action_modes=torch.where(policy_mask, 0, -1),
        trajectories=(),
    )


def score_for(batch):
    log_probs = (batch.old_log_probs + 0.03).detach().requires_grad_()
    values = torch.full_like(log_probs, 0.2, requires_grad=True)
    entropy = torch.full_like(log_probs, 0.7, requires_grad=True)
    return ActionScores(log_probs=log_probs, values=values, entropy=entropy)


def test_group_advantages_include_only_peers_and_handle_ties_and_singletons():
    batch = batch_for([[False, True, False, True]] * 6, [1, 3, 3, 5, 2, 2], [7, 2, 7, 7, 9, 9])
    reinforce = Reinforce().prepare(batch).advantages
    rloo = RLOO().prepare(batch).advantages
    grpo = GRPO().prepare(batch).advantages

    torch.testing.assert_close(reinforce[:, 1], torch.tensor([1.0, 3.0, 3.0, 5.0, 2.0, 2.0]))
    torch.testing.assert_close(rloo[:, 1], torch.tensor([-3.0, 3.0, 0.0, 3.0, 0.0, 0.0]))
    spread = math.sqrt(1.5)
    torch.testing.assert_close(grpo[:, 1], torch.tensor([-spread, 0.0, 0.0, spread, 0.0, 0.0]))
    for advantages in (reinforce, rloo, grpo):
        torch.testing.assert_close(advantages[:, 1], advantages[:, 3])
        assert torch.count_nonzero(advantages[~batch.policy_mask]) == 0


@pytest.mark.parametrize("mode", ["gae", "trajectory"])
def test_ppo_uses_action_steps_for_discount_and_value_bootstrapping(mode):
    batch = batch_for(
        [[False, True, False, False, True, True, False]],
        [1],
        [0],
        old_values=[[float("nan"), 0.2, 9, -9, 0.4, 0.6, 7]],
    )
    ppo = PPO(gamma=0.5, gae_lambda=0.8, normalize_advantages=False, advantage_mode=mode)
    targets = ppo.prepare(batch)

    expected_advantages = [0.024, 0.06, 0.4] if mode == "gae" else [0.05, 0.1, 0.4]
    expected_returns = [0.224, 0.46, 1.0] if mode == "gae" else [0.25, 0.5, 1.0]
    torch.testing.assert_close(targets.advantages[batch.policy_mask], torch.tensor(expected_advantages))
    torch.testing.assert_close(targets.returns[batch.policy_mask], torch.tensor(expected_returns))
    assert torch.count_nonzero(targets.advantages[~batch.policy_mask]) == 0
    assert torch.count_nonzero(targets.returns[~batch.policy_mask]) == 0


@pytest.mark.parametrize("name", ["reinforce", "rloo", "grpo", "ppo"])
def test_all_losses_have_finite_action_only_gradients(name):
    batch = batch_for([[False, True, False, True], [False, True, False, False]], [1, -0.25], [9, 9])
    algorithm = make_algorithm(name)
    current = score_for(batch)
    batch.old_log_probs.requires_grad_()
    batch.old_values.requires_grad_()
    batch.rewards.requires_grad_()
    targets = algorithm.prepare(batch)
    loss, metrics = algorithm.loss(batch, current, targets)

    assert torch.isfinite(loss)
    assert all(torch.isfinite(metric) and not metric.requires_grad for metric in metrics.values())
    loss.backward()
    assert torch.isfinite(current.log_probs.grad).all()
    assert torch.count_nonzero(current.log_probs.grad[batch.policy_mask]) > 0
    assert torch.count_nonzero(current.log_probs.grad[~batch.policy_mask]) == 0
    assert batch.old_log_probs.grad is batch.old_values.grad is batch.rewards.grad is None
    if name == "ppo":
        assert torch.count_nonzero(current.values.grad[batch.policy_mask]) > 0
        assert torch.count_nonzero(current.entropy.grad[batch.policy_mask]) > 0
        for gradient in (current.values.grad, current.entropy.grad):
            assert torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient[~batch.policy_mask]) == 0


@pytest.mark.parametrize("name", ["reinforce", "rloo", "grpo", "ppo"])
def test_empty_action_mask_yields_zero_without_nan(name):
    batch = batch_for([[False, False]], [1], [0])
    algorithm = make_algorithm(name)
    current = score_for(batch)
    loss, metrics = algorithm.loss(batch, current, algorithm.prepare(batch))

    assert loss.item() == 0.0
    assert all(torch.isfinite(metric) for metric in metrics.values())
    loss.backward()
    assert torch.count_nonzero(current.log_probs.grad) == 0


def test_grpo_clips_positive_and_negative_ratios_then_weights_responses_equally():
    batch = batch_for([[False, True, True], [False, True, False]], [1, 0], [0, 0])
    ratios = torch.tensor([[1.0, 1.5, 1.5], [1.0, 0.5, 1.0]])
    current = replace(score_for(batch), log_probs=batch.old_log_probs + ratios.log())
    algorithm = GRPO()

    loss, metrics = algorithm.loss(batch, current, algorithm.prepare(batch))

    assert loss.item() == pytest.approx(-0.2)
    assert metrics["clip_fraction"].item() == pytest.approx(1.0)


def test_grpo_reference_kl_matches_categorical_formula_and_excludes_nonactions():
    batch = batch_for([[False, True, False]], [1], [0])
    algorithm = GRPO(kl_coef=0.75)
    policy_logp = torch.tensor([[[0.99, 0.01], [0.75, 0.25], [0.01, 0.99]]]).log().requires_grad_()
    reference_logp = torch.full_like(policy_logp, 0.5).log().requires_grad_()
    current = replace(score_for(batch), distribution=policy_logp)
    reference = replace(score_for(batch), distribution=reference_logp)

    with pytest.raises(ValueError, match="requires current and reference action distributions"):
        algorithm.loss(batch, current, algorithm.prepare(batch))

    loss, metrics = algorithm.loss(batch, current, algorithm.prepare(batch), reference)
    expected_kl = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)

    assert metrics["reference_kl"].item() == pytest.approx(expected_kl)
    assert loss.item() == pytest.approx(0.75 * expected_kl)
    loss.backward()
    assert torch.count_nonzero(current.distribution.grad[batch.policy_mask]) > 0
    assert torch.count_nonzero(current.distribution.grad[~batch.policy_mask]) == 0
    assert reference.distribution.grad is None


def test_ppo_value_clipping_and_entropy_contribute_to_loss():
    batch = batch_for([[False, True]], [1], [0])
    current = replace(score_for(batch), values=torch.tensor([[9.0, 0.8]]), entropy=torch.tensor([[9.0, 0.5]]))
    targets = Targets(advantages=torch.tensor([[0.0, 0.0]]), returns=torch.tensor([[0.0, 1.0]]))

    loss, metrics = PPO(value_coef=0.5, entropy_coef=0.1).loss(batch, current, targets)

    assert metrics["value_loss"].item() == pytest.approx(0.32)
    assert loss.item() == pytest.approx(0.5 * 0.32 - 0.1 * 0.5)


def test_algorithm_registry_validates_names_and_passes_options():
    assert make_algorithm("ppo", gamma=0.7).gamma == 0.7
    with pytest.raises(ValueError, match="unknown algorithm"):
        make_algorithm("missing")
    with pytest.raises(ValueError, match="already registered"):
        register_algorithm("reinforce", Reinforce)
