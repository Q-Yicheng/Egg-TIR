from random import Random

import pytest

from egg_tir.benchmark import Benchmark, SPLITS, prompt_key
from egg_tir.environments import FaultEpisode, ReverseEnvironment, Task, WrappedEnvironment
from egg_tir.environments import make_environment


def _calls(env, task, style="tools"):
    return [text for kind, text in env.expert(task, style) if kind == "call"]


def test_direct_and_span_offer_different_tool_policies():
    env = ReverseEnvironment(
        weights={"direct": 1, "chain": 0, "span": 0},
        lengths={"direct": (4, 4), "span": (7, 7)},
        alphabet="ABCD",
    )
    rng = Random(12)
    for _ in range(10):
        task = env.sample(rng)
        source = task.prompt.split()[-1]
        assert task.stratum == "direct"
        assert len(source) == 4 and set(source) <= set("ABCD")
        assert task.answer == source[::-1]
        assert not _calls(env, task)
        episode = env.start(task, 0)
        assert episode.call("REV 0 4").status == "ERR"
        assert episode.finish(task.answer).success
        assert not episode.finish(" " + task.answer).success

    task = env.sample_stratum(rng, "span")
    source = task.prompt.split()[0]
    call, = _calls(env, task)
    start, stop = map(int, call.split()[1:])
    assert len(source) == 7 and stop - start < len(source)
    expected = source[:start] + source[start:stop][::-1] + source[stop:]
    assert task.answer == expected
    assert not _calls(env, task, "direct")
    assert env.start(task, 0).finish(expected).success
    assert env.start(task, 0).call(call).text == expected


def test_chain_requires_ordered_evidence_and_handles_retry():
    env = make_environment("reverse", tiers=["chain"])
    task = env.sample(Random(7))
    first, locate, last = _calls(env, task)
    episode = env.start(task, 8)
    assert locate == "LOC"
    assert first != last
    assert not episode.finish(task.answer).success
    assert episode.call(locate).status == "REJ"
    assert episode.call(last).status == "REJ"
    assert episode.call(first).status == "OK"
    assert episode.call(last).status == "REJ"
    assert episode.call(locate).text == last.split()[1]
    assert episode.call(last).text == task.answer
    assert episode.finish(task.answer).success
    assert not episode.finish(task.answer + "x").success
    assert not env.start(task, 8).finish(task.answer).success

    retry_calls = _calls(env, task, "retry")
    retried = FaultEpisode(env.start(task, 8), 8, first_status="TOUT")
    assert retry_calls == [first, first, locate, last]
    assert [retried.call(call).status for call in retry_calls] == ["TOUT", "OK", "OK", "OK"]
    assert retried.finish(task.answer).success


def test_chain_can_require_different_actions_for_the_same_prompt():
    env = ReverseEnvironment(tiers=["chain"], lengths={"chain": (5, 5)}, alphabet="012")
    rng = Random(22)
    seen = {}
    for _ in range(256):
        task = env.sample(rng)
        other = seen.get(task.prompt)
        if other is not None and task.answer != other.answer:
            assert task.task_id != other.task_id
            assert _calls(env, task)[:-1] == _calls(env, other)[:-1]
            assert _calls(env, task)[-1] != _calls(env, other)[-1]
            assert Benchmark(env).partition(task) == Benchmark(env).partition(other)
            return
        seen[task.prompt] = task
    pytest.fail("Did not sample distinct hidden-state variants")


@pytest.mark.parametrize(
    ("name", "strata"),
    [
        ("reverse", ("direct", "span", "chain")),
        ("search", ("multihop",)),
        ("stateful", ("transaction",)),
    ],
)
def test_benchmark_splits_stable_and_disjoint(name, strata):
    env = make_environment(name)
    benchmark = Benchmark(WrappedEnvironment(env), seed=64)
    visible, ids = set(), set()
    for split in SPLITS:
        actual = benchmark.suite(split, count=18, seed=23, strata=strata)
        assert actual == benchmark.suite(split, count=18, seed=23, strata=strata)
        assert {case.stratum for case in actual} == set(strata)
        assert len({case.signature for case in actual}) == len(actual)
        for case in actual:
            assert case.split_seed == 64 and case.suite_seed == 23
            assert benchmark.partition(case.task) == case.split == split
            assert prompt_key(case.task) not in visible
            assert case.task_id not in ids
            visible.add(prompt_key(case.task))
            ids.add(case.task_id)

        sampler = benchmark.for_split(split)
        task = sampler.sample(Random(100))
        assert benchmark.partition(task) == split
        assert sampler.expert_styles == env.expert_styles


def test_suite_cycles_explicit_strata_and_scenarios():
    env = ReverseEnvironment(weights=[1, 0, 0])
    benchmark = Benchmark(WrappedEnvironment(env), seed=64)
    cases = benchmark.suite(
        "dev", count=4, seed=23, strata=["span", "chain"], scenarios=["clean", "retry"]
    )
    assert [(case.stratum, case.scenario) for case in cases] == [
        ("span", "clean"), ("span", "retry"), ("chain", "clean"), ("chain", "retry")
    ]


def test_benchmark_reports_exhaustion_for_a_small_universe():
    class SmallEnvironment:
        def sample(self, rng):
            return Task("A single prompt", str(rng.randrange(2)))

    benchmark = Benchmark(SmallEnvironment(), max_attempts=4)
    first = Task("A single prompt", "0", task_id="custom-first")
    second = Task(" A  single prompt ", "1", task_id="custom-second")
    split = benchmark.partition(first)
    assert split == benchmark.partition(second)
    with pytest.raises(ValueError, match="Unable to sample a distinct"):
        benchmark.suite(split, count=2)


@pytest.mark.parametrize(
    "options",
    [
        {"tiers": ["direct", "direct"]},
        {"tiers": "direct"},
        {"weights": [0, 0, 0]},
        {"weights": [float("nan"), 0, 1]},
        {"lengths": {"chain": [2, 5]}},
        {"alphabet": "aaaa"},
    ],
)
def test_reverse_rejects_invalid_config(options):
    with pytest.raises(ValueError):
        ReverseEnvironment(**options)
