"""Command-line entry points for SFT, RL, and greedy evaluation."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .algorithms import make_algorithm
from .checkpoint import (
    load_checkpoint, load_training_state, restore_random_state, save_checkpoint, save_training_state,
)
from .config import MODEL_PRESETS, RunConfig, load_config
from .model import Transformer
from .training import SFTTrainer, Trainer, evaluate, summarize


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="egg-tir", description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    suite = subparsers.add_parser("suite", help="run a paired multi-seed experiment matrix")
    suite.add_argument("--config", type=Path, required=True)
    suite.add_argument("--output", type=Path, required=True)
    devices = suite.add_mutually_exclusive_group()
    devices.add_argument("--device", help="one PyTorch device for every stage")
    devices.add_argument("--devices", nargs="+", help="run independent jobs on these devices")
    suite.add_argument("--dry-run", action="store_true", help="validate and print the plan")
    report = subparsers.add_parser("report", help="regenerate reports from an experiment directory")
    report.add_argument("--output", type=Path, required=True)
    commands = {
        "sft": "train on synthetic expert trajectories",
        "train": "run on-policy reinforcement learning",
        "eval": "evaluate a checkpoint on freshly sampled tasks",
    }
    for phase, help_text in commands.items():
        command = subparsers.add_parser(phase, help=help_text)
        command.add_argument("--config", type=Path, help="YAML run settings")
        command.add_argument("--env", help="registered environment name")
        command.add_argument("--device", help="PyTorch device (default: cpu)")
        command.add_argument("--plugin", action="append", default=[], help="import a Python module with registrations")
        if phase == "eval":
            command.add_argument("--checkpoint", required=True, type=Path, help="model checkpoint")
            command.add_argument("--eval-seed", type=int, help="evaluation task seed")
            command.add_argument("--split", choices=("dev", "test"), help="held-out benchmark split")
            command.add_argument("--episodes", type=int, help="number of evaluation episodes")
            command.add_argument("--trace", type=Path, help="write complete per-episode traces as JSON")
            continue
        restart = command.add_mutually_exclusive_group()
        restart.add_argument("--checkpoint", type=Path, help="initialize weights from a checkpoint")
        restart.add_argument("--resume", type=Path, help="resume optimizer, weights, and RNGs from a training state")
        command.add_argument("--output", type=Path, default=Path("runs") / f"{phase}.pt")
        command.add_argument("--save-every", type=int, help="write a restart point every N completed steps")
        command.add_argument("--state-out", type=Path, help="restart point path (defaults to OUTPUT.state.pt)")
        command.add_argument("--steps", type=int, help="number of training batches")
        command.add_argument("--seed", type=int, help="model initialization and training seed")
        command.add_argument("--preset", choices=MODEL_PRESETS, help="base model size")
        if phase == "train":
            command.add_argument("--algorithm", help="registered algorithm name")
            command.add_argument("--update-epochs", type=int, help="learner passes per sampled batch")
    return parser


def _config(args: argparse.Namespace) -> RunConfig:
    config = load_config(args.config, preset=getattr(args, "preset", None))
    overrides = {
        "device": args.device,
        "steps": getattr(args, "steps", None),
        "seed": getattr(args, "seed", None),
        "eval_episodes": getattr(args, "episodes", None),
        "eval_seed": getattr(args, "eval_seed", None),
        "eval_split": getattr(args, "split", None),
        "update_epochs": getattr(args, "update_epochs", None),
    }
    if args.env is not None and args.env != config.environment.name:
        overrides["environment"] = replace(config.environment, name=args.env, options={})
    name = getattr(args, "algorithm", None)
    if name is not None and name != config.algorithm.name:
        overrides["algorithm"] = replace(config.algorithm, name=name, options={})
    return replace(config, **{key: value for key, value in overrides.items() if value is not None})


def _initialize(config: RunConfig) -> None:
    device = torch.device(config.device)
    if config.deterministic and device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(config.deterministic)
    torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.seed)


def _print_metrics(**metrics) -> None:
    print(json.dumps(metrics, ensure_ascii=False, allow_nan=False, sort_keys=True), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.phase in {"suite", "report"}:
        from .experiments import run_suite, summarize_suite

        try:
            if args.phase == "suite":
                result = run_suite(args.config, args.output, device=args.device, devices=args.devices, dry_run=args.dry_run)
                if args.dry_run:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                summarize_suite(args.output)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        if args.phase == "report" or not args.dry_run:
            print(f"Report: {args.output / 'report.md'}")
        return
    for module in args.plugin:
        importlib.import_module(module)
    try:
        config = _config(args)
        environment = config.environment.build(clean=args.phase == "sft")
        algorithm = (
            make_algorithm(config.algorithm.name, **config.algorithm.options)
            if args.phase == "train" else None
        )
        resume = getattr(args, "resume", None)
        save_every = getattr(args, "save_every", None)
        state_out = getattr(args, "state_out", None)
        if getattr(args, "preset", None) and (args.checkpoint is not None or resume is not None):
            raise ValueError("--preset applies to fresh models. Checkpoint models use their saved architecture.")
        if save_every is not None and save_every < 1:
            raise ValueError("--save-every must be positive")
        if state_out is not None and save_every is None:
            raise ValueError("--state-out requires --save-every")
        if save_every is not None:
            state_out = state_out or args.output.with_suffix(".state.pt")
            if state_out.resolve() == args.output.resolve():
                raise ValueError("inference output and training state must use different files")
        if config.benchmark_seed is not None and args.phase in {"sft", "train"}:
            from .benchmark import Benchmark

            environment = Benchmark(environment, seed=config.benchmark_seed).for_split(args.phase)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    _initialize(config)
    signature_settings = asdict(config)
    signature_settings.pop("steps")
    signature = hashlib.sha256(
        json.dumps(signature_settings, sort_keys=True).encode()
    ).hexdigest()
    restart_state = None
    if resume is not None:
        model, restart_state = load_training_state(resume, config.device, phase=args.phase, signature=signature)
    elif args.checkpoint is not None:
        model = load_checkpoint(args.checkpoint, config.device)
    else:
        model = Transformer(config.model).to(config.device)

    if args.phase == "eval":
        batch = evaluate(model, environment, config)
        _print_metrics(
            phase="eval", environment=config.environment.name,
            split=config.eval_split if config.benchmark_seed is not None else None,
            **summarize(batch),
        )
        if args.trace is not None:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            masks = batch.policy_mask.tolist()
            log_probs = batch.old_log_probs.tolist()
            trace = [
                {
                    **asdict(item),
                    "policy_mask": mask[:len(item.token_ids)],
                    "model_log_probs": row_log_probs[:len(item.token_ids)],
                    "split": config.eval_split if config.benchmark_seed is not None else None,
                    "tool_calls": item.tool_calls,
                    "tool_counts": item.tool_counts,
                    "status_counts": item.status_counts,
                }
                for item, mask, row_log_probs in zip(batch.trajectories, masks, log_probs)
            ]
            args.trace.write_text(json.dumps(trace, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        return

    if args.phase == "sft":
        trainer = SFTTrainer(model, environment, config)
    else:
        trainer = Trainer(model, environment, algorithm, config)
    completed = 0
    if restart_state is not None:
        completed = restart_state["steps"]
        if completed > config.steps:
            raise ValueError("--steps is the total step target and cannot precede the resume point")
        trainer.load_state_dict(restart_state["trainer_state"])
        restore_random_state(restart_state, torch.device(config.device))

    for step in range(completed + 1, config.steps + 1):
        _print_metrics(phase=args.phase, step=step, **trainer.step())
        if save_every is not None and (step % save_every == 0 or step == config.steps):
            save_training_state(
                state_out, model, phase=args.phase, steps=step, signature=signature,
                trainer_state=trainer.state_dict(),
            )
    save_checkpoint(args.output, model, phase=args.phase, steps=config.steps)
    _print_metrics(
        phase=args.phase,
        checkpoint=str(args.output),
        parameters=sum(parameter.numel() for parameter in model.parameters()),
    )
