import json
import random

import pytest
import torch

from egg_tir.checkpoint import load_checkpoint
from egg_tir.cli import main
from egg_tir.environments import make_environment
from egg_tir.protocol import Token
from egg_tir.sft import build_demonstration


@pytest.mark.parametrize("name", ["symbolic", "search", "stateful"])
def test_expert_replay_masks_observations_and_includes_retry(name):
    options = {"difficulty": "hard"} if name == "symbolic" else {}
    environment = make_environment(name, **options)
    task = environment.sample(random.Random(7))
    trajectory = build_demonstration(environment, task, "retry", seed=8)
    inside = False
    observations = 0
    for token, action in zip(trajectory.tokens, trajectory.policy_mask):
        if token == Token.OBS:
            inside = True
            observations += 1
        if inside:
            assert not action
        if token == Token.OBS_END:
            inside = False
    assert observations >= 2
    assert not inside
    assert trajectory.tokens[-1] == Token.ANS_END
    assert trajectory.policy_mask[-1]


def test_cli_checkpoint_and_repeatable_evaluation(tmp_path, capsys):
    config = tmp_path / "run.yaml"
    config.write_text(
        "steps: 1\nbatch_size: 2\ngroup_size: 2\neval_episodes: 2\n"
        "environment:\n  options:\n    difficulty: easy\n"
        "rollout:\n  max_new_tokens: 12\n",
        encoding="utf-8",
    )
    warm, trained = (tmp_path / name for name in ("warm.pt", "trained.pt"))
    options = ["--config", str(config)]
    main(["sft", *options, "--output", str(warm)])
    main(["train", *options, "--algorithm", "ppo", "--checkpoint", str(warm), "--output", str(trained)])
    original, updated = load_checkpoint(warm), load_checkpoint(trained)
    assert any(not torch.equal(before, after) for before, after in zip(original.parameters(), updated.parameters()))

    trace = tmp_path / "trace.json"
    eval_args = ["eval", *options, "--checkpoint", str(trained), "--trace", str(trace)]
    capsys.readouterr()
    main(eval_args)
    first = json.loads(capsys.readouterr().out)
    main(eval_args)
    second = json.loads(capsys.readouterr().out)
    for result in (first, second):
        for key in ("wall_seconds", "generation_seconds", "tool_seconds", "verifier_seconds"):
            result.pop(key, None)
    assert first == second
    assert first["episodes"] == 2
    records = json.loads(trace.read_text(encoding="utf-8"))
    assert sum(row["tool_calls"] for row in records) == second["tool_calls"]
    for row in records:
        assert len(row["token_ids"]) == len(row["policy_mask"]) == len(row["model_log_probs"])
        assert sum(row["policy_mask"]) == row["generated_tokens"]


@pytest.mark.parametrize("phase", ["sft", "train"])
def test_resume_matches_uninterrupted_weights(tmp_path, phase):
    specification = tmp_path / "run.yaml"
    specification.write_text(
        "batch_size: 3\ngroup_size: 2\nrollout_batch_size: 2\nlearner_microbatch_size: 2\n"
        "environment:\n  options:\n    difficulty: easy\n"
        "rollout:\n  max_new_tokens: 9\n",
        encoding="utf-8",
    )
    partial = tmp_path / "partial.pt"
    resumed = tmp_path / "resumed.pt"
    regular = tmp_path / "regular.pt"
    flags = [phase, "--config", str(specification)]
    if phase == "train":
        flags += ["--algorithm", "ppo"]
    main([*flags, "--steps", "1", "--save-every", "1", "--output", str(partial)])
    main([*flags, "--steps", "3", "--resume", str(partial.with_suffix(".state.pt")), "--output", str(resumed)])
    main([*flags, "--steps", "3", "--output", str(regular)])
    actual, expected = load_checkpoint(resumed).state_dict(), load_checkpoint(regular).state_dict()
    assert all(torch.equal(actual[name], expected[name]) for name in expected)


def test_microbatch_learning_preserves_full_batch_objective():
    from copy import deepcopy
    from dataclasses import replace

    from egg_tir.algorithms import make_algorithm
    from egg_tir.config import RunConfig
    from egg_tir.model import Transformer
    from egg_tir.rollout import RolloutConfig
    from egg_tir.training import Trainer

    config = RunConfig(batch_size=3, group_size=2, rollout=RolloutConfig(max_new_tokens=12))
    torch.manual_seed(7)
    model = Transformer(config.model)
    environment = make_environment("symbolic", difficulty="easy")
    objective = make_algorithm("ppo")
    micro = Trainer(deepcopy(model), environment, objective, replace(config, learner_microbatch_size=2))
    full = Trainer(model, environment, objective, config)
    entire, divided = full.step(), micro.step()
    for key in ("loss", "grad_norm", "policy_loss", "value_loss", "entropy", "advantage_mean"):
        assert entire[key] == pytest.approx(divided[key], abs=1e-6), key
    assert entire["generated_tokens"] == divided["generated_tokens"]


def test_bf16_replay_failure_restarts_step_in_fp32(monkeypatch):
    from copy import deepcopy
    from dataclasses import replace

    from egg_tir import training
    from egg_tir.algorithms import make_algorithm
    from egg_tir.config import RunConfig
    from egg_tir.model import Transformer
    from egg_tir.rollout import RolloutConfig

    original = training.score_actions

    def score(model, batch, **options):
        scores = original(model, batch, **options)
        if batch.precision == "bf16":
            scores = replace(scores, log_probs=scores.log_probs + batch.policy_mask)
        return scores

    monkeypatch.setattr(training, "score_actions", score)
    config = RunConfig(batch_size=2, group_size=2, rollout=RolloutConfig(max_new_tokens=8))
    torch.manual_seed(9)
    model = Transformer(config.model)
    reference = deepcopy(model)
    environment = make_environment("symbolic", difficulty="easy")
    objective = make_algorithm("ppo")
    recovered = training.Trainer(model, environment, objective, replace(config, precision="bf16")).step()
    expected = training.Trainer(reference, environment, objective, config).step()
    assert recovered["precision"] == "fp32"
    assert recovered["rejected_bf16_log_prob_error"] > 0.9
    assert recovered["generated_tokens"] == expected["generated_tokens"]
    assert recovered["old_log_prob_max_abs_error"] == expected["old_log_prob_max_abs_error"]
    assert all(torch.equal(left, right) for left, right in zip(model.parameters(), reference.parameters()))
