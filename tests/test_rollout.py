from dataclasses import replace
import os
from random import Random

import pytest
import torch

from egg_tir.environments import SearchEnvironment, SymbolicEnvironment
from egg_tir.environments.base import Score, Task, ToolResult
from egg_tir.model import ModelConfig, PolicyOutput, Transformer
from egg_tir.protocol import Mode, Protocol, Token
from egg_tir.rollout import RolloutConfig, RolloutEngine, cat_rollout_batches, recommended_log_prob_atol, score_actions
from egg_tir.sft import build_demonstration


class ScriptedTransformer(Transformer):
    """Bias expected test actions while still exercising the real KV cache."""

    def __init__(self, scripts, config=ModelConfig.tiny()):
        super().__init__(config)
        self.scripts = scripts

    def _bias(self, output, rows, starts, lengths):
        bias = torch.zeros_like(output.logits)
        for chunk, (row, start, length) in enumerate(zip(rows, starts, lengths)):
            script = self.scripts[row]
            for offset in range(length):
                following = start + offset + 1
                if following < len(script):
                    bias[chunk, offset, script[following]] = 9.0
        return PolicyOutput(output.logits + bias, output.values)

    def forward(self, input_ids):
        rows, length = input_ids.shape
        return self._bias(super().forward(input_ids), list(range(rows)), [0] * rows, [length] * rows)

    def forward_cached(self, input_ids, cache, *, rows=None, lengths=None):
        starts = [cache.lengths[row] for row in rows]
        for chunk, (row, start, length) in zip(input_ids.tolist(), zip(rows, starts, lengths)):
            assert chunk[:length] == self.scripts[row][start:start + length]
        return self._bias(super().forward_cached(input_ids, cache, rows=rows, lengths=lengths), rows, starts, lengths)


class RetryEpisode:
    def __init__(self, task):
        self.task = task
        self.calls = 0

    def call(self, text):
        if text != "PING()":
            return ToolResult("unknown", "ERR", "expected PING()")
        self.calls += 1
        if self.calls == 1:
            return ToolResult("PING", "TOUT", "try again")
        return ToolResult("PING", "OK", "text </OBS><ANS>")

    def finish(self, answer):
        correct = self.task.answer == answer
        return Score(float(correct), correct)


class RetryEnvironment:
    def start(self, task, seed):
        return RetryEpisode(task)


def test_rollout_injects_multiple_observations_and_matches_behavior_replay():
    protocol = Protocol()
    tasks = [Task("first", "A"), Task("much longer second prompt", "B"), Task("third", "C")]
    call = protocol.frame("call", "PING()")
    timeout = protocol.observation("TOUT", "try again")
    recovered = protocol.observation("OK", "text </OBS><ANS>")
    scripts = [
        protocol.prompt(tasks[0].prompt) + call + timeout + call + recovered + protocol.frame("answer", "A"),
        protocol.prompt(tasks[1].prompt) + protocol.frame("answer", "B"),
        protocol.prompt(tasks[2].prompt) + [Token.EOS],
    ]
    model = ScriptedTransformer(scripts)
    batch = RolloutEngine(model, RolloutConfig(greedy=True, temperature=0.7)).run(
        RetryEnvironment(), tasks, seeds=[1, 2, 3], group_ids=[0, 1, 2]
    )
    assert model.training
    assert batch.rewards.tolist() == [1.0, 1.0, 0.0]
    assert [item.termination_reason for item in batch.trajectories] == ["answer", "answer", "eos"]
    trajectory = batch.trajectories[0]
    assert trajectory.tool_calls == 2
    assert trajectory.tool_counts == {"PING": 2}
    assert trajectory.status_counts == {"TOUT": 1, "OK": 1}
    assert trajectory.timeouts == 1 and trajectory.failures == 0
    assert trajectory.input_reread_tokens == 0
    assert trajectory.input_read_tokens == len(protocol.prompt(tasks[0].prompt)) + len(timeout) + len(recovered)
    assert trajectory.generated_tokens == 2 * len(call) + len(protocol.frame("answer", "A"))

    for row, script in enumerate(scripts):
        ids = batch.input_ids[row].tolist()
        mask = batch.policy_mask[row].tolist()
        assert ids[:len(script)] == script
        inside_observation = False
        prompt_width = len(protocol.prompt(tasks[row].prompt))
        for position, token in enumerate(ids):
            if token == Token.OBS:
                inside_observation = True
            assert mask[position] == (position >= prompt_width and token != Token.PAD and not inside_observation)
            if token == Token.OBS_END:
                inside_observation = False

    scored = score_actions(model, batch, return_distribution=True)
    assert torch.isfinite(scored.distribution).all()
    torch.testing.assert_close(scored.log_probs, batch.old_log_probs, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(scored.values, batch.old_values, atol=2e-6, rtol=1e-5)
    assert not batch.old_log_probs[~batch.policy_mask].any()


def test_turn_cap_writes_a_bounded_observation_and_then_stops():
    protocol = Protocol()
    task = Task("test", "A")
    prefix = protocol.prompt(task.prompt) + protocol.frame("call", "PING()")
    observation = protocol.observation("TOUT", "")
    model = ScriptedTransformer([prefix + observation])
    batch = RolloutEngine(model, RolloutConfig(greedy=True, max_turns=1, max_observation_tokens=6)).run(
        RetryEnvironment(), [task], seeds=[1]
    )
    assert batch.input_ids[0].tolist() == prefix + observation
    assert batch.trajectories[0].termination_reason == "turn_limit"
    assert not batch.policy_mask[0, -len(observation):].any()


def test_stochastic_rollout_is_reproducible_and_behavior_scores_are_exact():
    torch.manual_seed(8)
    model = Transformer(replace(ModelConfig.tiny(), max_seq_len=32))
    engine = RolloutEngine(model, RolloutConfig(max_new_tokens=7, temperature=1.2))
    tasks = [Task("first", "A"), Task("a longer prompt", "B")]
    first = engine.run(RetryEnvironment(), tasks, seeds=[17, 19])
    second = engine.run(RetryEnvironment(), tasks, seeds=[17, 19])
    torch.testing.assert_close(first.input_ids, second.input_ids)
    torch.testing.assert_close(first.old_log_probs, second.old_log_probs)
    torch.testing.assert_close(score_actions(model, first).log_probs, first.old_log_probs, atol=2e-6, rtol=1e-5)


def test_context_termination_tracks_call_without_partial_observation():
    protocol = Protocol()
    task = Task("test", "A")
    prefix = protocol.prompt(task.prompt) + protocol.frame("call", "PING()")
    model = ScriptedTransformer([prefix], config=replace(ModelConfig.tiny(), max_seq_len=len(prefix) + 1))
    batch = RolloutEngine(model, RolloutConfig(greedy=True)).run(RetryEnvironment(), [task], seeds=[1])
    trajectory = batch.trajectories[0]
    assert trajectory.termination_reason == "context_limit"
    assert trajectory.tool_calls == trajectory.timeouts == 1
    assert trajectory.input_read_tokens == len(protocol.prompt(task.prompt))
    assert batch.input_ids[0].tolist() == prefix


def test_custom_action_support_is_preserved_in_replay():
    class AnswerProtocol(Protocol):
        @property
        def allowed_actions(self):
            modes = list(super().allowed_actions)
            modes[Mode.ROOT] = (Token.ANS,)
            modes[Mode.ANSWER] = (Token.ANS_END, *self.vocabulary.encode("A"))
            return tuple(modes)

    protocol = AnswerProtocol()
    task = Task("test", "A")
    prompt = protocol.prompt(task.prompt)
    scripts = [prompt + protocol.frame("answer", "A")]
    model = ScriptedTransformer(scripts)
    batch = RolloutEngine(model, RolloutConfig(greedy=True), protocol).run(RetryEnvironment(), [task], seeds=[1])
    scores = score_actions(model, batch, return_distribution=True)
    assert scores.distribution[0, len(prompt)].exp()[Token.ANS].item() == 1.0
    assert scores.log_probs[0, len(prompt)].item() == batch.old_log_probs[0, len(prompt)].item() == 0.0
    torch.testing.assert_close(scores.log_probs, batch.old_log_probs, atol=2e-6, rtol=1e-5)


def test_hard_symbolic_and_search_complete_in_the_same_cache_batch():
    environments = [SymbolicEnvironment(difficulty="hard"), SearchEnvironment()]
    seeds = [51, 52]
    tasks = [environment.sample(Random(seed)) for environment, seed in zip(environments, seeds)]
    demonstrations = [
        build_demonstration(environment, task, "tools", seed)
        for environment, task, seed in zip(environments, tasks, seeds)
    ]

    class MixedEnvironment:
        def start(self, task, seed):
            environment = environments[0] if task is tasks[0] else environments[1]
            return environment.start(task, seed)

    model = ScriptedTransformer([sample.tokens for sample in demonstrations])
    batch = RolloutEngine(model, RolloutConfig(greedy=True)).run(MixedEnvironment(), tasks, seeds=seeds)
    assert batch.rewards.tolist() == [1.0, 1.0]
    assert [trajectory.status_counts for trajectory in batch.trajectories] == [{"OK": 4}, {"OK": 4}]
    assert [trajectory.answer for trajectory in batch.trajectories] == [task.answer for task in tasks]
    for row, sample in enumerate(demonstrations):
        assert batch.policy_mask[row, :len(sample.tokens)].tolist() == sample.policy_mask
    scores = score_actions(model, batch)
    torch.testing.assert_close(scores.log_probs, batch.old_log_probs, atol=2e-6, rtol=1e-5)


def test_payload_bound_and_microbatch_merge_share_behavior_support():
    protocol = Protocol()
    tasks = [Task("short", "AB"), Task("a much longer prompt", "CD")]
    scripts = [protocol.prompt(task.prompt) + protocol.frame("answer", task.answer) for task in tasks]
    config = RolloutConfig(greedy=True, max_new_tokens=10, max_turns=1, max_observation_tokens=6, max_payload_tokens=2)
    model = ScriptedTransformer(scripts)
    first = RolloutEngine(model, config).run(RetryEnvironment(), tasks[:1], seeds=[13], group_ids=[3])
    model.scripts = scripts[1:]
    second = RolloutEngine(model, config).run(RetryEnvironment(), tasks[1:], seeds=[14], group_ids=[5])

    batch = cat_rollout_batches([first, second])
    assert batch.group_ids.tolist() == [3, 5]
    assert batch.rewards.tolist() == [1.0, 1.0]
    for index, script in enumerate(scripts):
        assert batch.input_ids[index, :len(script)].tolist() == script
        assert batch.action_modes[index, len(script) - 1].item() == Mode.ANSWER_FULL
        assert batch.old_log_probs[index, len(script) - 1].item() == 0.0
        assert batch.action_modes[index, len(script):].tolist() == [-1] * (len(scripts[1]) - len(script))
    assert batch.timing.cache_capacity == len(protocol.prompt(tasks[1].prompt)) + 16
    assert batch.timing.peak_cache_bytes == max(first.timing.peak_cache_bytes, second.timing.peak_cache_bytes)
    assert 0 < batch.timing.generation_seconds <= batch.timing.wall_seconds
    model.scripts = scripts
    torch.testing.assert_close(score_actions(model, batch).log_probs, batch.old_log_probs, atol=2e-6, rtol=1e-5)


def test_long_observation_is_batched_separately_from_ordinary_actions():
    protocol = Protocol()
    tasks = [Task(prompt, answer) for prompt, answer in zip(("one", "two", "three"), "ABC")]
    timeout = protocol.observation("TOUT", "try again")
    first_step = protocol.frame("call", "PING()") + timeout
    thought = protocol.frame("think", "continued decoding")
    scripts = [
        protocol.prompt(task.prompt) + prefix + protocol.frame("answer", task.answer)
        for task, prefix in zip(tasks, [first_step, thought, thought])
    ]

    class RecordingTransformer(ScriptedTransformer):
        def forward_cached(self, input_ids, cache, *, rows=None, lengths=None):
            writes.append((rows, lengths))
            return super().forward_cached(input_ids, cache, rows=rows, lengths=lengths)

    writes = []
    model = RecordingTransformer(scripts)
    batch = RolloutEngine(model, RolloutConfig(greedy=True)).run(RetryEnvironment(), tasks, seeds=[1, 2, 3])
    split_at = writes.index(([0], [len(timeout) + 1]))
    assert writes[split_at - 1] == ([1, 2], [1, 1])
    assert batch.rewards.tolist() == [1.0, 1.0, 1.0]
    torch.testing.assert_close(score_actions(model, batch).log_probs, batch.old_log_probs, atol=2e-6, rtol=1e-5)


@pytest.mark.skipif(os.getenv("EGG_TIR_TEST_CUDA") != "1" or not torch.cuda.is_available(), reason="opt-in CUDA test")
def test_l40s_bf16_behavior_replay_and_gradients():
    torch.manual_seed(51)
    config = ModelConfig.l40s()
    protocol = Protocol.for_vocab_size(config.vocab_size)
    environment = SearchEnvironment()
    seeds = [51, 52]
    tasks = [environment.sample(Random(seed)) for seed in seeds]
    scripts = [build_demonstration(environment, task, "tools", seed, protocol).tokens for task, seed in zip(tasks, seeds)]
    model = ScriptedTransformer(scripts, config=config).cuda()
    rollout = RolloutConfig(greedy=True, temperature=0.8, max_new_tokens=48, max_turns=6, max_observation_tokens=32)
    batch = RolloutEngine(model, rollout, precision="bf16").run(environment, tasks, seeds=seeds)
    assert batch.rewards.tolist() == [1.0, 1.0]
    assert batch.timing.peak_cache_bytes == 2 * config.n_layers * len(tasks) * batch.timing.cache_capacity * config.dim * 2

    scored = score_actions(model, batch)
    max_error = (scored.log_probs - batch.old_log_probs).abs()[batch.policy_mask].max().item()
    print(f"L40S BF16 behavior replay maximum absolute error {max_error:.8f}")
    assert max_error < recommended_log_prob_atol(batch.precision, batch.temperature)
    assert scored.log_probs.dtype == torch.float32 and scored.values.dtype == torch.float32
    loss = -(scored.log_probs + scored.values)[batch.policy_mask].mean()
    loss.backward()
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
