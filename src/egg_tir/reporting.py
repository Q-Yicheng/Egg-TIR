"""Reports from paired held-out traces and immutable experiment manifests."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import fmean

from .experiments import _atomic_text, _digest, _file_digest, _read_json, _read_metrics, _write_json

_METRICS = (
    "success", "reward", "tool_calls", "failures", "timeouts", "rejections",
    "generated_tokens", "input_read_tokens", "input_reread_tokens", "trajectory_wall_seconds",
)


def _completion(folder: Path) -> dict:
    path = folder / "complete.json"
    if not path.is_file():
        raise ValueError(f"Stage is incomplete: {folder}")
    complete = _read_json(path)
    request = _read_json(folder / "request.json")
    fingerprint = request.pop("sha256", None)
    if fingerprint != complete["request_sha256"] or _digest(request) != fingerprint:
        raise ValueError(f"Stage request has changed: {folder}")
    return complete


def _checked_file(folder: Path, complete: dict, name: str) -> Path:
    path = folder / name
    if _file_digest(path) != complete["artifacts"][name]:
        raise ValueError(f"Completed artifact changed: {path}")
    return path


def _evaluation(folder: Path, expected: int, checkpoint: str, suite_fingerprint: str) -> dict:
    complete = _completion(folder)
    request = _read_json(folder / "request.json")
    if request["suite_sha256"] != suite_fingerprint or request["source_checkpoint_sha256"] != checkpoint:
        raise ValueError(f"Evaluation checkpoint or suite does not match: {folder}")
    trace = _read_json(_checked_file(folder, complete, "trace.json"))
    if not isinstance(trace, list) or len(trace) != expected:
        raise ValueError(f"Expected {expected} evaluation episodes in {folder}")
    indexed = {(row.get("task_id") or f"episode-{row['seed']}", row["seed"]): row for row in trace}
    if len(indexed) != len(trace):
        raise ValueError(f"Duplicate paired episode keys in {folder}")
    return indexed


def _training(folder: Path, suite_fingerprint: str, source: str | None) -> dict:
    complete = _completion(folder)
    request = _read_json(folder / "request.json")
    if request["suite_sha256"] != suite_fingerprint or request["source_checkpoint_sha256"] != source:
        raise ValueError(f"Training checkpoint or suite does not match: {folder}")
    _checked_file(folder, complete, "checkpoint.pt")
    logs = [row for row in _read_metrics(_checked_file(folder, complete, "metrics.jsonl")) if "step" in row]
    result = {
        "steps": len(logs), "checkpoint_sha256": complete["artifacts"]["checkpoint.pt"],
        "last_attempt_wall_seconds": complete["wall_seconds"], "attempts": complete["attempts"],
    }
    totals = (
        "step_seconds", "rollout_seconds", "learner_seconds", "generation_seconds", "tool_seconds",
        "verifier_seconds", "generated_tokens", "action_tokens", "tool_calls", "groups_with_reward_variation",
    )
    peaks = ("peak_cache_bytes", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "old_log_prob_max_abs_error")
    for key in totals:
        if all(key in row for row in logs) and logs:
            result[key] = sum(row[key] for row in logs)
    for key in peaks:
        if values := [row[key] for row in logs if key in row]:
            result[key] = max(values)
    if precisions := Counter(row["precision"] for row in logs if "precision" in row):
        result["precision_steps"] = dict(precisions)
        rejected = [row["rejected_bf16_log_prob_error"] for row in logs if "rejected_bf16_log_prob_error" in row]
        result["fp32_retries"] = len(rejected)
        if rejected:
            result["peak_rejected_bf16_log_prob_error"] = max(rejected)
            result["precision_retry_overhead_seconds"] = sum(
                row.get("precision_retry_overhead_seconds", 0.0) for row in logs
            )
    if result.get("rollout_seconds", 0) > 0 and "generated_tokens" in result:
        result["rollout_generated_tokens_per_second"] = result["generated_tokens"] / result["rollout_seconds"]
    return result


def _seed_interval(values: dict[int, float]) -> dict:
    units = list(values.values())
    estimate = fmean(units)
    interval = None
    if len(units) > 1:
        rng = Random(13491)
        bootstrap = sorted(fmean(rng.choices(units, k=len(units))) for _ in range(1000))
        interval = [bootstrap[24], bootstrap[974]]
    return {"mean": estimate, "ci95": interval, "seed_values": values}


def _measure(row: dict) -> dict[str, float]:
    calls = row.get("tools", [])
    statuses = row.get("status_counts", Counter(call.get("status") for call in calls))
    return {
        "success": float(row["success"]),
        "reward": float(row["reward"]),
        "tool_calls": float(row.get("tool_calls", len(calls))),
        "failures": float(statuses.get("ERR", 0)),
        "timeouts": float(statuses.get("TOUT", 0)),
        "rejections": float(statuses.get("REJ", 0)),
        "generated_tokens": float(row["generated_tokens"]),
        "input_read_tokens": float(row["input_read_tokens"]),
        "input_reread_tokens": float(row["input_reread_tokens"]),
        "trajectory_wall_seconds": float(row["wall_seconds"]),
    }


def _strata(evaluation: dict[int, dict[str, dict]]) -> dict:
    arms = next(iter(evaluation.values())).keys()
    seeds = list(evaluation)
    first = evaluation[seeds[0]]["baseline"]
    assignment = {key: row.get("stratum") or "unstratified" for key, row in first.items()}
    for seed in seeds:
        for arm in arms:
            actual = {key: row.get("stratum") or "unstratified" for key, row in evaluation[seed][arm].items()}
            if actual != assignment:
                raise ValueError(f"Evaluation episodes or strata do not match for seed {seed}, arm {arm}")
    measured = {
        seed: {arm: {key: _measure(row) for key, row in rows.items()} for arm, rows in seed_rows.items()}
        for seed, seed_rows in evaluation.items()
    }

    def metrics_for(keys: list[tuple[str, int]]) -> dict:
        arm_metrics = {
            arm: {
                metric: _seed_interval({seed: fmean(measured[seed][arm][key][metric] for key in keys) for seed in seeds})
                for metric in _METRICS
            }
            for arm in arms
        }
        pairs = {}
        for low, high in combinations(arms, 2):
            pairs[f"{high} - {low}"] = {
                metric: _seed_interval({
                    seed: fmean(measured[seed][high][key][metric] - measured[seed][low][key][metric] for key in keys)
                    for seed in seeds
                })
                for metric in _METRICS
            }
        tool_counts = {}
        for arm in arms:
            per_seed = {}
            for seed in seeds:
                counts = Counter()
                for key in keys:
                    row = evaluation[seed][arm][key]
                    counts.update(row.get("tool_counts", Counter(call["tool"] for call in row.get("tools", []))))
                per_seed[seed] = dict(counts)
            tool_counts[arm] = per_seed
        return {
            "paired_episodes_per_seed": len(keys), "distinct_task_ids": len({key[0] for key in keys}),
            "arms": arm_metrics, "pairs": pairs, "tool_counts_by_seed": tool_counts,
        }

    by_stratum = {
        name: metrics_for([key for key, stratum in assignment.items() if stratum == name])
        for name in sorted(set(assignment.values()))
    }
    return {"overall": metrics_for(list(assignment)), "by_stratum": by_stratum}


def _cell(metric: dict, *, percent: bool = False, signed: bool = False) -> str:
    scale = 100 if percent else 1
    spec = "+.2f" if signed else ".2f"
    formatted = format(metric["mean"] * scale, spec)
    if percent:
        formatted += " pp" if signed else "%"
    if interval := metric["ci95"]:
        formatted += f" [{interval[0] * scale:{spec}}, {interval[1] * scale:{spec}}]"
    return formatted


def _metric_table(summary: dict) -> list[str]:
    result = [
        "| Arm | Success | Reward | Calls / episode | Generated tokens / episode | Δ success vs. SFT |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, measurements in summary["arms"].items():
        comparison = summary["pairs"].get(f"{arm} - baseline")
        delta = _cell(comparison["success"], percent=True, signed=True) if comparison else "—"
        result.append(
            f"| {arm} | {_cell(measurements['success'], percent=True)} | {_cell(measurements['reward'])} | "
            f"{_cell(measurements['tool_calls'])} | {_cell(measurements['generated_tokens'])} | {delta} |"
        )
    return result


def _markdown(report: dict) -> str:
    lines = [
        "# Agentic RL experiment results", "",
        f"Run fingerprint `{report['suite_sha256']}`", "",
        report["uncertainty"], "",
    ]
    for name, benchmark in report["benchmarks"].items():
        budget = benchmark["training_budget_per_arm"]
        lines.extend([
            f"## {name}", "",
            f"Each RL arm sampled {budget['trajectories']} trajectories across {budget['rollout_batches']} batches "
            f"and used {budget['learner_updates']} optimizer updates per seed. "
            f"Every arm started from its seed's shared SFT checkpoint.", "",
        ])
        for case, measurements in benchmark["evaluation"].items():
            total = measurements["overall"]
            lines.extend([
                f"### {case}", "", f"{total['paired_episodes_per_seed']} paired episodes per seed.", "",
                *_metric_table(total), "",
            ])
            for stratum, stratum_metrics in measurements["by_stratum"].items():
                lines.extend([
                    f"#### {stratum}", "", f"{stratum_metrics['paired_episodes_per_seed']} paired episodes per seed.", "",
                    *_metric_table(stratum_metrics), "",
                ])
        lines.extend([
            "### Training telemetry", "",
            "| Arm | Training seed | Total step time (s) | Rollout tokens/s | Peak allocated GPU bytes | Old log-prob error | FP32 retries |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for arm, per_seed in benchmark["training"].items():
            for seed, measurements in per_seed.items():
                def cell(key: str) -> str:
                    return f"{measurements[key]:.5g}" if key in measurements else "—"

                lines.append(
                    f"| {arm} | {seed} | {cell('step_seconds')} | {cell('rollout_generated_tokens_per_second')} | "
                    f"{cell('peak_cuda_allocated_bytes')} | {cell('old_log_prob_max_abs_error')} | {cell('fp32_retries')} |"
                )
        lines.append("")
    return "\n".join(lines)


def summarize(output: Path) -> dict:
    manifest = _read_json(output / "manifest.json")
    fingerprint = manifest.pop("sha256", None)
    if manifest.get("version") != 1 or _digest(manifest) != fingerprint:
        raise ValueError(f"Invalid suite manifest in {output}")
    suite = manifest["suite"]
    report = {
        "version": 1,
        "suite_sha256": fingerprint,
        "software": manifest["software"],
        "hardware": manifest["hardware"],
        "training_seeds": suite["seeds"],
        "uncertainty": "Intervals are 95% bootstrap percentile intervals across training seeds, conditional on this "
                       "frozen evaluation sample. Each paired improvement is computed within seed and episode before "
                       "aggregating. Single-seed runs omit intervals.",
        "benchmarks": {},
    }
    algorithms = [item["name"] for item in suite["algorithms"]]
    for benchmark in suite["benchmarks"]:
        name = benchmark["name"]
        training = {arm: {} for arm in ["sft", *algorithms]}
        evaluation = {case: {} for case in benchmark["evaluation"]}
        for seed in suite["seeds"]:
            folder = output / name / f"seed-{seed}"
            training["sft"][seed] = _training(folder / "sft", fingerprint, None)
            warm = training["sft"][seed]["checkpoint_sha256"]
            identities = {"baseline": warm}
            for arm in algorithms:
                training[arm][seed] = _training(folder / arm / "train", fingerprint, warm)
                identities[arm] = training[arm][seed]["checkpoint_sha256"]
            for case, config in benchmark["evaluation"].items():
                evaluation[case][seed] = {
                    arm: _evaluation(folder / arm / "eval" / case, config["eval_episodes"], checkpoint, fingerprint)
                    for arm, checkpoint in identities.items()
                }
        config = benchmark["config"]
        report["benchmarks"][name] = {
            "training_budget_per_arm": {
                "rollout_batches": config["steps"],
                "trajectories": config["steps"] * config["batch_size"] * config["group_size"],
                "learner_updates": config["steps"] * config["update_epochs"],
                "max_new_tokens": config["rollout"]["max_new_tokens"],
                "max_turns": config["rollout"]["max_turns"],
                "sft_steps": suite["sft_steps"] or config["steps"],
            },
            "training": training,
            "evaluation": {
                case: {**_strata(seeds), "eval_seed": benchmark["evaluation"][case]["eval_seed"]}
                for case, seeds in evaluation.items()
            },
        }
    _write_json(output / "report.json", report)
    _atomic_text(output / "report.md", _markdown(report))
    return report
