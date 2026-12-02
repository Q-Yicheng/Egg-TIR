import json
import threading
from pathlib import Path
from subprocess import CompletedProcess

import pytest
import yaml

from egg_tir import experiments
from egg_tir.config import load_config
from egg_tir.experiments import load_suite, run_suite, summarize_suite


def suite_file(tmp_path, **overrides):
    base = tmp_path / "presets"
    base.mkdir(exist_ok=True)
    (base / "run.yaml").write_text("steps: 2\nbatch_size: 2\ngroup_size: 3\neval_episodes: 2\n", encoding="utf-8")
    path = tmp_path / "matrix.yaml"
    config = {
        "version": 1,
        "device": "cpu",
        "seeds": [5],
        "sft_steps": 1,
        "save_every": 1,
        "algorithms": {"grpo": {"options": {"clip_ratio": 0.12}}, "ppo": {}},
        "benchmarks": {
            "toy": {
                "config": "presets/run.yaml",
                "eval_cases": {"clean": {}, "fault": {"environment": {"error_probability": 0.1}}},
            },
        },
    }
    config.update(overrides)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def arg(command, name):
    return Path(command[command.index(name) + 1])


class FakeClient:
    def __init__(self):
        self.calls = []
        self.fail_training_once = False
        self.barrier = None
        self.active_devices = set()
        self.lock = threading.Lock()

    def __call__(self, command, *, stdout, stderr, check):
        phase = command[3]
        config = load_config(arg(command, "--config"))
        with self.lock:
            self.calls.append((phase, config, command))
            assert config.device not in self.active_devices
            self.active_devices.add(config.device)
        try:
            if phase == "sft" and self.barrier:
                self.barrier.wait(timeout=4)
            if phase == "eval":
                checkpoint = arg(command, "--checkpoint")
                trained = checkpoint.parent.name == "train"
                rows = [
                    {
                        "seed": i, "task_id": f"task-{i}", "stratum": f"stratum-{i}",
                        "success": trained and i == 0, "reward": int(trained and i == 0),
                        "wall_seconds": 0.01, "generated_tokens": 2, "input_read_tokens": 12,
                        "input_reread_tokens": 0, "tool_calls": 1,
                        "tool_counts": {"COUNT": 1}, "status_counts": {},
                    }
                    for i in range(config.eval_episodes)
                ]
                arg(command, "--trace").write_text(json.dumps(rows), encoding="utf-8")
                print(json.dumps({"phase": phase, "episodes": len(rows)}), file=stdout)
                return CompletedProcess(command, 0)

            checkpoint = arg(command, "--output")
            if phase == "train" and self.fail_training_once:
                self.fail_training_once = False
                checkpoint.with_suffix(".state.pt").write_text("partial", encoding="utf-8")
                print(json.dumps({"phase": phase, "step": 1, "generated_tokens": 12}), file=stdout)
                print("interruption", file=stderr)
                return CompletedProcess(command, 99)
            start = 2 if "--resume" in command else 1
            for step in range(start, config.steps + 1):
                print(json.dumps({"phase": phase, "step": step, "step_seconds": 0.3, "peak_cache_bytes": 200}), file=stdout)
            checkpoint.write_text(f"{phase}-{config.seed}-{config.algorithm.name}", encoding="utf-8")
            print(json.dumps({"phase": phase, "checkpoint": str(checkpoint)}), file=stdout)
            return CompletedProcess(command, 0)
        finally:
            with self.lock:
                self.active_devices.remove(config.device)


def test_dry_run_resolves_relative_configs_and_pairs_robustness_cases(tmp_path):
    path = suite_file(tmp_path)
    output = tmp_path / "never-created"
    dry = run_suite(path, output, devices=["cuda:0", "cuda:1"], dry_run=True)
    assert not output.exists()
    assert dry["jobs"] == [{"benchmark": "toy", "seed": 5, "device": "cuda:0"}]
    config = dry["suite"]["benchmarks"][0]
    assert config["config"]["environment"]["error_probability"] == 0
    assert config["evaluation"]["fault"]["environment"]["error_probability"] == 0.1
    assert config["evaluation"]["clean"]["eval_seed"] == config["evaluation"]["fault"]["eval_seed"]
    with pytest.raises(ValueError, match="only once"):
        load_suite(path, devices=["cuda", "cuda:0"])


def test_suite_reuses_sft_and_completed_pairs_and_records_deltas(tmp_path, monkeypatch):
    path = suite_file(tmp_path, seeds=[5, 8])
    output = tmp_path / "run"
    client = FakeClient()
    monkeypatch.setattr(experiments, "_run_command", client)
    report = run_suite(path, output)
    phases = [item[0] for item in client.calls]
    assert phases.count("sft") == 2
    assert phases.count("train") == 4
    assert phases.count("eval") == 12
    train = [(config, command) for phase, config, command in client.calls if phase == "train"]
    assert [config.algorithm.options for config, _ in train][0] == {"clip_ratio": 0.12}
    assert {arg(command, "--checkpoint") for config, command in train if config.seed == 5} == {
        output / "toy" / "seed-5" / "sft" / "checkpoint.pt",
    }
    summary = report["benchmarks"]["toy"]["evaluation"]["clean"]
    pair = summary["overall"]["pairs"]["grpo - baseline"]["success"]
    assert pair == {"mean": 0.5, "ci95": [0.5, 0.5], "seed_values": {5: 0.5, 8: 0.5}}
    assert summary["by_stratum"]["stratum-0"]["arms"]["ppo"]["success"]["mean"] == 1
    assert report["benchmarks"]["toy"]["training_budget_per_arm"]["trajectories"] == 12
    assert (output / "report.md").is_file()
    assert run_suite(path, output) == summarize_suite(output) == report
    assert len(client.calls) == len(phases)

    checkpoint = output / "toy" / "seed-5" / "sft" / "checkpoint.pt"
    checkpoint.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Completed artifact changed"):
        run_suite(path, output)


def test_suite_restarts_failed_stage_using_exact_training_state(tmp_path, monkeypatch):
    path = suite_file(tmp_path)
    output = tmp_path / "run"
    client = FakeClient()
    client.fail_training_once = True
    monkeypatch.setattr(experiments, "_run_command", client)
    with pytest.raises(RuntimeError, match="train exited 99"):
        run_suite(path, output)
    report = run_suite(path, output)
    assert sum(phase == "sft" for phase, _, _ in client.calls) == 1
    resume = [command for phase, _, command in client.calls if phase == "train" and "--resume" in command]
    assert len(resume) == 1
    assert "--checkpoint" not in resume[0]
    assert (arg(resume[0], "--resume").parent / "attempt-0001.stderr.log").read_text().strip() == "interruption"
    assert report["benchmarks"]["toy"]["training"]["grpo"][5]["steps"] == 2
    assert report["benchmarks"]["toy"]["training"]["grpo"][5]["attempts"] == 2
    assert report["benchmarks"]["toy"]["evaluation"]["clean"]["overall"]["arms"]["grpo"]["success"]["ci95"] is None


def test_device_pool_overlaps_separate_jobs_and_rejects_changed_plan(tmp_path, monkeypatch):
    path = suite_file(tmp_path, seeds=[5, 8])
    output = tmp_path / "run"
    client = FakeClient()
    client.barrier = threading.Barrier(2)
    monkeypatch.setattr(experiments, "_run_command", client)
    monkeypatch.setattr(experiments, "_hardware", lambda devices: {"devices": {item: {} for item in devices}})
    run_suite(path, output, devices=["cuda:0", "cuda:1"])
    devices = {config.seed: config.device for _, config, _ in client.calls}
    assert devices == {5: "cuda:0", 8: "cuda:1"}
    with pytest.raises(ValueError, match="inputs or runtime changed"):
        run_suite(path, output, devices=["cuda:1", "cuda:0"])


def test_matrix_refuses_evaluation_overrides_that_change_task_domain(tmp_path):
    path = suite_file(tmp_path, benchmarks={"toy": {
        "config": "presets/run.yaml",
        "eval_overrides": {"environment": {"options": {"difficulty": "easy"}}},
    }})
    with pytest.raises(ValueError, match="benchmark task domain"):
        load_suite(path)
