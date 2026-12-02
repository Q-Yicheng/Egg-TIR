from random import Random

import pytest

from egg_tir.environments import (
    Argument,
    FaultConfig,
    FaultEpisode,
    RewardShaping,
    Sandbox,
    SearchEnvironment,
    StatefulEnvironment,
    SymbolicEnvironment,
    Task,
    Tool,
    ToolRegistry,
    WrappedEnvironment,
    environment_names,
    make_environment,
    parse_call,
)


def test_tool_schema_and_episode_state():
    def append(state, value, count):
        state.extend([value] * count)
        return " ".join(state)

    tool = Tool("APPEND", (Argument("value"), Argument("count", int)), append)
    registry = ToolRegistry([tool])
    task = Task("Append some words.", "x")
    first = Sandbox(task, registry, [])
    second = Sandbox(task, registry, [])

    assert parse_call('APPEND("a,b", 2)') == ("APPEND", ("a,b", "2"))
    assert first.call('append "red fox" 1').text == "red fox"
    assert first.call('APPEND("blue", 2)').text == "red fox blue blue"
    assert second.call("APPEND x 1").text == "x"
    for invalid in ("APPEND", "APPEND x z", 'APPEND "x', "APPEND(x,,1)", "OTHER x", ""):
        assert first.call(invalid).status == "ERR"
    assert first.call("APPEND x 0").text == "red fox blue blue"
    assert first.finish("x").success
    assert not first.finish(" x").success
    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool)


def test_symbolic_difficulties_and_state_dependence():
    easy = SymbolicEnvironment("easy")
    easy_task = easy.sample(Random(0))
    assert list(easy.expert(easy_task, "direct")) == [("answer", easy_task.answer)]
    assert easy.start(easy_task, 1).finish(easy_task.answer).reward == 1

    hard = SymbolicEnvironment("hard")
    task = hard.sample(Random(8))
    calls = [text for kind, text in hard.expert(task, "tools") if kind == "call"]
    first = hard.start(task, 1)
    second = hard.start(task, 1)

    assert [parse_call(text)[0] for text in calls] == ["REV", "SUM", "SHIFT", "ADD"]
    assert first.call(calls[0]).status == "OK"
    assert first.call(calls[1]).text != second.call(calls[1]).text
    assert first.call(calls[2]).status == "OK"
    assert first.call(calls[3]).text == task.answer
    assert first.call("REV -1 2").status == "ERR"


def test_search_gates_multihop_and_supports_fuzzy_matching():
    env = SearchEnvironment(top_k=1)
    task = env.sample(Random(2))
    search, read, follow, open_target = [
        text for kind, text in env.expert(task, "tools") if kind == "call"
    ]
    topic = search.split()[1]
    assert topic == "atlas"
    source_id = read.split()[1]
    target_id = open_target.split()[1]
    first = env.start(task, 1)
    second = env.start(task, 1)

    assert first.call(read).status == "REJ"
    assert first.call(follow).text == "EMPTY"
    assert first.call("SEARCH zzzzzzzz").text == "EMPTY"
    assert first.call("SEARCH(atls)").text.split()[0] == source_id
    assert first.call("SEARCH chart").text.split()[0] == source_id
    assert first.call(follow).text == "EMPTY"
    assert follow.split()[1] in first.call(read).text
    assert first.call("SEARCH record").text == "EMPTY"
    assert first.call(open_target).status == "REJ"
    assert first.call(follow).text.split()[0] == target_id
    assert first.call(open_target).text == f"Code {task.answer}."
    assert first.finish(task.answer).success
    assert not first.finish("wrong").success
    assert not second.finish(task.answer).success
    assert second.call(follow).text == "EMPTY"
    assert second.call(open_target).status == "REJ"

    wider = SearchEnvironment(top_k=2).start(task, 1)
    assert len(wider.call(search).text.split("; ")) == 2


def test_stateful_fault_does_not_commit_or_change_private_state():
    env = StatefulEnvironment()
    task = env.sample(Random(7))
    calls = [text for kind, text in env.expert(task, "retry") if kind == "call"]
    assert calls[0] == calls[1] == "START"
    first = FaultEpisode(env.start(task, 0), 0, first_status="TOUT")
    second = env.start(task, 0)

    assert first.call(calls[0]).status == "TOUT"
    assert first.call(calls[2]).status == "ERR"
    assert not first.finish(task.answer).success
    assert first.call(calls[1]).status == "OK"
    assert first.call(calls[2]).status == "OK"
    assert first.call(calls[3]).text == task.answer
    assert first.finish(task.answer).success
    assert not second.finish(task.answer).success
    assert second.call("COMMIT").status == "ERR"


def test_composed_budget_fault_and_reward():
    env = WrappedEnvironment(
        SymbolicEnvironment("easy"),
        fault=FaultConfig(error_probability=1),
        max_calls=1,
        shaping=RewardShaping(call_cost=0.25, format_bonus=0.2),
    )
    task = env.sample(Random(0))
    first = env.start(task, 2)
    second = env.start(task, 2)
    assert first.call("REV 0 2").status == "ERR"
    assert first.call("SHIFT 1").status == "REJ"
    assert first.finish(task.answer).reward == pytest.approx(0.7)
    assert first.finish(None).reward == -0.5
    assert second.call("REV 0 2").status == "ERR"
    assert second.finish(task.answer).reward == pytest.approx(0.95)
    with pytest.raises(ValueError, match="probabilities"):
        FaultConfig(0.6, 0.5)
    with pytest.raises(ValueError, match="finite"):
        RewardShaping(format_bonus=float("nan"))


def test_allowlist_precedes_faults_and_consumes_budget():
    env = WrappedEnvironment(
        SymbolicEnvironment("easy"),
        fault=FaultConfig(timeout_probability=1),
        max_calls=2,
        shaping=RewardShaping(call_cost=0.1),
        allowed_tools=["rev"],
    )
    task = env.sample(Random(0))
    episode = env.start(task, 1)
    assert episode.call("SHIFT 2").text == "tool disabled"
    assert episode.call("rev 0 2").status == "TOUT"
    assert episode.call("REV 0 2").text == "call budget exhausted"
    assert episode.finish(task.answer).reward == pytest.approx(0.7)

    base = SymbolicEnvironment("easy")
    allowed = WrappedEnvironment(base, allowed_tools=["rev"]).start(task, 1)
    denied = WrappedEnvironment(base, allowed_tools=[]).start(task, 1)
    assert allowed.call("REV(0, 2)").status == "OK"
    assert denied.call("REV(0, 2)").status == "REJ"
    with pytest.raises(ValueError, match="collection"):
        WrappedEnvironment(base, allowed_tools="REV")
    with pytest.raises(ValueError, match="Invalid allowed tool name"):
        WrappedEnvironment(base, allowed_tools=["?"])


def test_fault_seed_is_per_episode():
    env = SymbolicEnvironment("easy")
    task = env.sample(Random(0))
    fault = FaultConfig(0.25, 0.25)
    left = FaultEpisode(env.start(task, 1), 10, fault)
    right = FaultEpisode(env.start(task, 1), 10, fault)
    statuses = [left.call("SHIFT 0").status for _ in range(20)]
    assert statuses == [right.call("SHIFT 0").status for _ in range(20)]
    assert set(statuses) == {"OK", "ERR", "TOUT"}


@pytest.mark.parametrize(
    "env",
    [
        SymbolicEnvironment("easy"),
        SymbolicEnvironment("hard"),
        SearchEnvironment(),
        StatefulEnvironment(),
    ],
)
def test_expert_styles_are_executable(env):
    for seed in range(8):
        task = env.sample(Random(seed))
        for style in env.expert_styles:
            episode = env.start(task, seed)
            if style == "retry":
                episode = FaultEpisode(episode, seed, first_status="ERR")
            statuses = []
            for kind, text in env.expert(task, style):
                if kind == "call":
                    statuses.append(episode.call(text).status)
                if kind == "answer":
                    assert episode.finish(text).success
            if style == "retry":
                assert statuses.pop(0) == "ERR"
            assert all(status == "OK" for status in statuses)


def test_builtin_environment_registry():
    assert {"search", "stateful", "symbolic"}.issubset(environment_names())
    assert make_environment("symbolic", difficulty="hard") == SymbolicEnvironment("hard")
    with pytest.raises(ValueError, match="Unknown environment"):
        make_environment("missing")
