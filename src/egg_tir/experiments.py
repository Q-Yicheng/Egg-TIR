"""Run a versioned, resumable matrix of paired agentic RL experiments."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import run as _run_command
from tempfile import NamedTemporaryFile
from typing import Any

import torch
import yaml

from .algorithms import make_algorithm
from .config import AlgorithmConfig, RunConfig, config_from_mapping, load_config


@dataclass(frozen=True)
class Benchmark:
    name: str
    config: RunConfig
    evaluation: dict[str, RunConfig]


@dataclass(frozen=True)
class Suite:
    devices: tuple[str, ...]
    seeds: tuple[int, ...]
    benchmarks: tuple[Benchmark, ...]
    algorithms: tuple[AlgorithmConfig, ...]
    sft_steps: int | None
    save_every: int | None


@dataclass(frozen=True)
class Artifact:
    path: Path
    sha256: str


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1024 * 1024):
            result.update(data)
    return result.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _mapping(value: Any, name: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping with string keys")
    return value.copy()


def _options(value: Any, name: str, allowed: set[str]) -> dict:
    result = _mapping(value, name)
    if unknown := result.keys() - allowed:
        raise ValueError(f"Unknown {name} field(s): {', '.join(sorted(unknown))}")
    return result


def _name(value: str, kind: str) -> str:
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value) is None:
        raise ValueError(f"Invalid {kind} name: {value!r}")
    return value


def _seed(value: Any, name: str) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"{name} must be a nonnegative 63-bit integer")
    return value


def _positive_or_none(value: Any, name: str) -> int | None:
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(f"{name} must be a positive integer")
    return value


def _merge(base: dict, overrides: dict) -> dict:
    result = base.copy()
    for key, value in overrides.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _devices(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("devices must be a nonempty sequence")
    devices = []
    for item in value:
        if not isinstance(item, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", item):
            raise ValueError(f"Invalid device {item!r}; use cpu, cuda, or cuda:N")
        devices.append(f"cuda:{int(item.split(':')[-1]) if ':' in item else 0}" if item.startswith("cuda") else item)
    if len(set(devices)) != len(devices):
        raise ValueError("Each device may appear only once")
    if len(devices) > 1 and "cpu" in devices:
        raise ValueError("List CUDA devices only when using a device pool")
    return tuple(devices)


def _evaluation_config(base: RunConfig, benchmark: str, case: str, raw: dict, eval_seed: int) -> RunConfig:
    overrides = _options(raw, f"evaluation case {case}", {
        "environment", "rollout", "eval_batch_size", "eval_episodes", "eval_split", "eval_strata",
    })
    if "environment" in overrides:
        environment = _mapping(overrides["environment"], "evaluation environment")
        if {"name", "options", "split", "split_seed", "train_fraction", "validation_fraction"} & environment.keys():
            raise ValueError("Evaluation cases must retain the benchmark task domain. Use a separate benchmark for domain changes.")
    if "rollout" in overrides:
        _mapping(overrides["rollout"], "evaluation rollout")
    configuration = _merge(asdict(base), overrides)
    configuration["eval_seed"] = int(_digest([eval_seed, benchmark, configuration["eval_split"]])[:16], 16) % 2**63
    return config_from_mapping(configuration)


def load_suite(path: str | Path, *, device: str | None = None, devices: Sequence[str] | None = None) -> Suite:
    """Resolve and validate all input configs before constructing any jobs."""
    path = Path(path).resolve()
    raw = _options(
        yaml.safe_load(path.read_text(encoding="utf-8")), "suite",
        {"version", "device", "devices", "seeds", "eval_seed", "sft_steps", "save_every", "algorithms", "benchmarks"},
    )
    if type(raw.get("version")) is not int or raw["version"] != 1:
        raise ValueError("Suite YAML must declare version: 1")
    if (device is not None and devices is not None) or {"device", "devices"} <= raw.keys():
        raise ValueError("Provide either device or devices")
    pool = _devices(devices if devices is not None else [device] if device is not None else raw.get("devices", [raw.get("device", "cpu")]))
    if not isinstance(raw.get("seeds"), list) or not raw["seeds"]:
        raise ValueError("seeds must be a nonempty list")
    seeds = tuple(_seed(seed, "training seed") for seed in raw["seeds"])
    if len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct")
    eval_seed = _seed(raw.get("eval_seed", 10017), "eval_seed")
    sft_steps = _positive_or_none(raw.get("sft_steps"), "sft_steps")
    save_every = _positive_or_none(raw.get("save_every"), "save_every")
    algorithms = []
    for name, settings in _mapping(raw.get("algorithms"), "algorithms").items():
        _name(name, "algorithm")
        if name in {"baseline", "sft"}:
            raise ValueError(f"{name} is reserved for the frozen SFT model")
        options = _options(settings, f"algorithm {name}", {"options"}).get("options", {})
        options = _mapping(options, f"algorithm {name} options")
        algorithms.append(AlgorithmConfig(name=name, options=options))
    if not algorithms:
        raise ValueError("Provide at least one RL algorithm")
    objectives = [make_algorithm(item.name, **item.options) for item in algorithms]
    benchmarks = []
    for name, settings in _mapping(raw.get("benchmarks"), "benchmarks").items():
        _name(name, "benchmark")
        entry = _options(settings, f"benchmark {name}", {"config", "eval_overrides", "eval_cases"})
        if {"eval_overrides", "eval_cases"} <= entry.keys():
            raise ValueError("Provide either eval_overrides or eval_cases for each benchmark")
        filename = entry.get("config")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"Benchmark {name} needs a RunConfig YAML path")
        base = load_config(path.parent / filename)
        for item, objective in zip(algorithms, objectives):
            if objective.requires_value_head and not base.model.value_head:
                raise ValueError(f"Benchmark {name} requires a value head for {item.name}")
            if objective.max_update_epochs is not None and base.update_epochs > objective.max_update_epochs:
                raise ValueError(f"Benchmark {name} has too many update epochs for {item.name}")
        if base.rollout.greedy:
            raise ValueError(f"Benchmark {name} must collect stochastic training rollouts")
        base.environment.build()
        cases = _mapping(entry.get("eval_cases", {"heldout": entry.get("eval_overrides", {})}), "eval_cases")
        if not cases:
            raise ValueError(f"Benchmark {name} needs at least one evaluation case")
        evaluation = {
            case: _evaluation_config(base, name, _name(case, "evaluation case"), overrides, eval_seed)
            for case, overrides in cases.items()
        }
        for config in evaluation.values():
            config.environment.build()
        benchmarks.append(Benchmark(name, base, evaluation))
    if not benchmarks:
        raise ValueError("Provide at least one benchmark")
    return Suite(pool, seeds, tuple(benchmarks), tuple(algorithms), sft_steps, save_every)


def _software() -> dict:
    package = Path(__file__).parent
    files = {path.relative_to(package).as_posix(): _file_digest(path) for path in sorted(package.rglob("*.py"))}
    try:
        package_version = version("egg-tir")
    except PackageNotFoundError:
        package_version = "source"
    return {
        "package": package_version,
        "source_sha256": _digest(files),
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
    }


def _hardware(devices: tuple[str, ...]) -> dict:
    result = {"architecture": platform.machine(), "system": platform.system(), "devices": {}}
    for device in devices:
        if device == "cpu":
            details = {"type": "cpu", "name": platform.processor() or platform.machine()}
        else:
            index = int(device.split(":")[1])
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise ValueError(f"Requested device {device} is unavailable")
            properties = torch.cuda.get_device_properties(index)
            details = {
                "type": "cuda", "name": properties.name, "memory_bytes": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
            }
        result["devices"][device] = details
    return result


@contextmanager
def _suite_lock(output: Path) -> Iterator[None]:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lock:
        try:
            import fcntl
        except ImportError:
            import msvcrt

            lock.write(b"0")
            lock.flush()
            lock.seek(0)
            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            acquire = lambda: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as error:
            raise RuntimeError(f"Another run is using {output}") from error
        yield


def _read_metrics(path: Path, *, allow_partial: bool = False) -> list[dict]:
    records = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if allow_partial and number + 1 == len(lines):
                continue
            raise
        if not isinstance(record, dict) or "phase" not in record:
            raise ValueError(f"Invalid metric row in {path}")
        records.append(record)
    return records


def _collect_metrics(folder: Path, phase: str, steps: int) -> list[dict]:
    attempts = sorted(folder.glob("attempt-*.jsonl"))
    records = [
        record for path in attempts for record in _read_metrics(path, allow_partial=path != attempts[-1])
        if record["phase"] == phase
    ]
    if phase == "eval":
        if not records:
            raise ValueError(f"No evaluation metrics in {folder}")
        return [records[-1]]
    by_step = {record["step"]: record for record in records if "step" in record}
    if by_step.keys() != set(range(1, steps + 1)):
        raise ValueError(f"Incomplete training metrics in {folder}")
    return [by_step[step] for step in range(1, steps + 1)] + [record for record in records if "step" not in record][-1:]


def _stage(
    folder: Path,
    phase: str,
    config: RunConfig,
    suite_fingerprint: str,
    *,
    source: Artifact | None = None,
    save_every: int | None = None,
) -> Artifact:
    folder.mkdir(parents=True, exist_ok=True)
    configuration = asdict(config)
    config_path = folder / "config.yaml"
    request_path = folder / "request.json"
    complete = folder / "complete.json"
    output = folder / ("trace.json" if phase == "eval" else "checkpoint.pt")
    metrics = folder / "metrics.jsonl"
    state = folder / "checkpoint.state.pt"
    request = {
        "suite_sha256": suite_fingerprint,
        "phase": phase,
        "config": configuration,
        "source_checkpoint_sha256": source.sha256 if source else None,
        "save_every": save_every,
    }
    fingerprint = _digest(request)
    if request_path.exists():
        recorded = _read_json(request_path)
        recorded_fingerprint = recorded.pop("sha256", None)
        recorded_config = config_from_mapping(yaml.safe_load(config_path.read_text(encoding="utf-8")))
        if recorded_fingerprint != fingerprint or _digest(recorded) != fingerprint or _digest(asdict(recorded_config)) != _digest(configuration):
            raise ValueError(f"Stage inputs changed in {folder}")
    else:
        if any(path != config_path for path in folder.iterdir()):
            raise ValueError(f"Unexpected files in new stage {folder}")
        _atomic_text(config_path, yaml.safe_dump(configuration, sort_keys=True))
        _write_json(request_path, {**request, "sha256": fingerprint})
    if complete.exists():
        marker = _read_json(complete)
        if marker["request_sha256"] != fingerprint:
            raise ValueError(f"Stage completion does not match inputs in {folder}")
        for name, checksum in marker["artifacts"].items():
            if _file_digest(folder / name) != checksum:
                raise ValueError(f"Completed artifact changed: {folder / name}")
        return Artifact(output, marker["artifacts"][output.name])

    command = [sys.executable, "-m", "egg_tir", phase, "--config", str(config_path)]
    if phase == "eval":
        if source is None:
            raise ValueError("Evaluation requires a checkpoint")
        command.extend(["--checkpoint", str(source.path), "--trace", str(output)])
    else:
        command.extend(["--output", str(output)])
        if save_every is not None:
            command.extend(["--save-every", str(save_every)])
        if state.is_file():
            command.extend(["--resume", str(state)])
        elif source is not None:
            command.extend(["--checkpoint", str(source.path)])
    attempt_number = len(list(folder.glob("attempt-*.jsonl"))) + 1
    attempt = folder / f"attempt-{attempt_number:04d}"
    _write_json(attempt.with_suffix(".command.json"), {"argv": command, "request_sha256": fingerprint})
    start = time.perf_counter()
    with attempt.with_suffix(".jsonl").open("w", encoding="utf-8") as stdout, attempt.with_suffix(".stderr.log").open("w", encoding="utf-8") as stderr:
        completed = _run_command(command, stdout=stdout, stderr=stderr, check=False)
    wall_seconds = time.perf_counter() - start
    if completed.returncode:
        raise RuntimeError(f"{phase} exited {completed.returncode}. See {attempt.with_suffix('.stderr.log')}")
    if not output.is_file():
        raise RuntimeError(f"{phase} did not produce {output}")
    records = _collect_metrics(folder, phase, config.steps)
    _atomic_text(metrics, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))
    files = [output, metrics]
    if state.is_file():
        files.append(state)
    checksums = {file.name: _file_digest(file) for file in files}
    _write_json(complete, {
        "request_sha256": fingerprint, "artifacts": checksums, "argv": command,
        "attempts": attempt_number, "wall_seconds": wall_seconds,
    })
    return Artifact(output, checksums[output.name])


def _dispatch_job(output: Path, suite: Suite, benchmark: Benchmark, seed: int, device: str, fingerprint: str, stop: threading.Event) -> None:
    folder = output / benchmark.name / f"seed-{seed}"
    base = replace(benchmark.config, seed=seed, device=device)
    if stop.is_set():
        return
    warm = _stage(folder / "sft", "sft", replace(base, steps=suite.sft_steps or base.steps), fingerprint, save_every=suite.save_every)

    def evaluate(arm: Path, checkpoint: Artifact) -> None:
        for case, evaluation in benchmark.evaluation.items():
            if stop.is_set():
                return
            config = replace(evaluation, seed=seed, device=device)
            _stage(arm / "eval" / case, "eval", config, fingerprint, source=checkpoint)

    evaluate(folder / "baseline", warm)
    for algorithm in suite.algorithms:
        if stop.is_set():
            return
        arm = folder / algorithm.name
        trained = _stage(arm / "train", "train", replace(base, algorithm=algorithm), fingerprint, source=warm, save_every=suite.save_every)
        evaluate(arm, trained)


def run_suite(
    path: str | Path,
    output: str | Path,
    *,
    device: str | None = None,
    devices: Sequence[str] | None = None,
    dry_run: bool = False,
) -> dict:
    """Run sequential stages per seed, with one independent worker per device."""
    suite = load_suite(path, device=device, devices=devices)
    output = Path(output).resolve()
    jobs = [(benchmark, seed) for benchmark in suite.benchmarks for seed in suite.seeds]
    manifest = {
        "version": 1,
        "suite": asdict(suite),
        "jobs": [
            {"benchmark": benchmark.name, "seed": seed, "device": suite.devices[index % len(suite.devices)]}
            for index, (benchmark, seed) in enumerate(jobs)
        ],
    }
    if dry_run:
        return manifest
    manifest.update(software=_software(), hardware=_hardware(suite.devices))
    fingerprint = _digest(manifest)
    manifest["sha256"] = fingerprint
    stop = threading.Event()

    def worker(index: int, selected_device: str) -> None:
        try:
            for benchmark, seed in jobs[index::len(suite.devices)]:
                _dispatch_job(output, suite, benchmark, seed, selected_device, fingerprint, stop)
        except BaseException:
            stop.set()
            raise

    with _suite_lock(output):
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            existing = _read_json(manifest_path)
            old_fingerprint = existing.pop("sha256", None)
            if old_fingerprint != fingerprint or _digest(existing) != fingerprint:
                raise ValueError(f"Suite inputs or runtime changed in {output}. Choose a new output directory.")
        else:
            if any(path.name != ".lock" for path in output.iterdir()):
                raise ValueError(f"Suite output must be empty or contain a matching manifest: {output}")
            _write_json(manifest_path, manifest)

        with ThreadPoolExecutor(max_workers=len(suite.devices)) as workers:
            futures = [workers.submit(worker, index, selected) for index, selected in enumerate(suite.devices)]
            for future in as_completed(futures):
                future.result()
        return summarize_suite(output)


def summarize_suite(output: str | Path) -> dict:
    """Rebuild the JSON and Markdown reports from completed stages."""
    from .reporting import summarize

    return summarize(Path(output).resolve())
