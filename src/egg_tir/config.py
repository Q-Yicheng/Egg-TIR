"""Configuration for training, evaluation, and the command-line interface."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from .environments import make_environment
from .environments.base import Environment
from .environments.wrappers import FaultConfig, RewardShaping, WrappedEnvironment
from .model import ModelConfig
from .rollout import RolloutConfig


@dataclass(frozen=True)
class EnvironmentConfig:
    name: str = "symbolic"
    options: dict[str, Any] = field(default_factory=dict)
    max_calls: int | None = None
    allowed_tools: tuple[str, ...] | list[str] | None = None
    error_probability: float = 0.0
    timeout_probability: float = 0.0
    call_cost: float = 0.0
    format_bonus: float = 0.0

    def build(self, *, clean: bool = False) -> Environment:
        env = make_environment(self.name, **self.options)
        if clean:
            return env
        fault = FaultConfig(self.error_probability, self.timeout_probability)
        shaping = RewardShaping(call_cost=self.call_cost, format_bonus=self.format_bonus)
        return WrappedEnvironment(
            env, fault=fault, max_calls=self.max_calls, shaping=shaping, allowed_tools=self.allowed_tools
        )


@dataclass(frozen=True)
class AlgorithmConfig:
    name: str = "grpo"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    model: ModelConfig = field(default_factory=ModelConfig.tiny)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    seed: int = 17
    device: str = "cpu"
    precision: str = "fp32"
    cpu_threads: int = 1
    deterministic: bool = True
    steps: int = 3
    batch_size: int = 4
    group_size: int = 4
    rollout_batch_size: int | None = None
    learner_microbatch_size: int | None = None
    update_epochs: int = 1
    learning_rate: float = 0.001
    sft_learning_rate: float | None = None
    max_grad_norm: float = 1.0
    verify_log_probs: bool = True
    fp32_fallback: bool = True
    log_prob_atol: float | None = None
    eval_episodes: int = 4
    eval_seed: int = 10017
    eval_split: str = "test"
    eval_batch_size: int | None = None
    eval_strata: tuple[str, ...] | None = None
    benchmark_seed: int | None = None
    sft_styles: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("cpu_threads", "steps", "batch_size", "group_size", "update_epochs", "eval_episodes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("rollout_batch_size", "learner_microbatch_size", "eval_batch_size"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        if self.rollout_batch_size is not None and self.rollout_batch_size % self.group_size:
            raise ValueError("rollout_batch_size must be a multiple of group_size")
        for name in ("seed", "eval_seed", "benchmark_seed"):
            value = getattr(self, name)
            if name == "benchmark_seed" and value is None:
                continue
            if type(value) is not int or not 0 <= value < 2**63:
                raise ValueError(f"{name} must be a nonnegative 63-bit integer")
        for name in ("learning_rate", "sft_learning_rate", "max_grad_norm", "log_prob_atol"):
            value = getattr(self, name)
            if name in {"log_prob_atol", "sft_learning_rate"} and value is None:
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("precision must be fp32 or bf16")
        if self.eval_split not in {"dev", "test"}:
            raise ValueError("eval_split must be dev or test")
        for name in ("sft_styles", "eval_strata"):
            sequence = getattr(self, name)
            if sequence is not None:
                if not isinstance(sequence, (tuple, list)) or not sequence or any(
                    not isinstance(item, str) or not item for item in sequence
                ):
                    raise ValueError(f"{name} must be a nonempty sequence of names")
                object.__setattr__(self, name, tuple(sequence))


MODEL_PRESETS = {
    "tiny": ModelConfig.tiny,
    "small": ModelConfig,
    "gpu": ModelConfig.gpu,
    "l40s": lambda: ModelConfig.l40s(),
}


def _mapping(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value.copy()


def load_config(path: str | Path | None = None, *, preset: str | None = None) -> RunConfig:
    """Load YAML over dataclass defaults, with an optional CLI model preset."""
    try:
        parsed = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path is not None else None
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {path}: {exc}") from exc
    return config_from_mapping({} if parsed is None else parsed, preset=preset)


def config_from_mapping(mapping: dict, *, preset: str | None = None) -> RunConfig:
    """Resolve a run configuration from an in-memory YAML-compatible mapping."""
    data = _mapping(mapping, "configuration")
    model = _mapping(data.pop("model", {}), "model")
    model_preset = preset or model.get("preset", "tiny")
    model.pop("preset", None)
    if model_preset not in MODEL_PRESETS:
        raise ValueError(f"unknown model preset {model_preset!r}")
    data["model"] = replace(MODEL_PRESETS[model_preset](), **model)
    data["rollout"] = RolloutConfig(**_mapping(data.pop("rollout", {}), "rollout"))
    for key, config_type in (("environment", EnvironmentConfig), ("algorithm", AlgorithmConfig)):
        settings = _mapping(data.pop(key, {}), key)
        if "options" in settings:
            settings["options"] = _mapping(settings["options"], f"{key}.options")
        data[key] = config_type(**settings)
    return RunConfig(**data)
