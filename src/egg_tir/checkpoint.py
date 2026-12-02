"""Versioned, portable policy checkpoints shared by SFT, RL, and evaluation."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .model import ModelConfig, Transformer


def _save_atomic(path: str | Path, payload: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=destination.parent, delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            torch.save(payload, temporary)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def save_checkpoint(path: str | Path, model: Transformer, *, phase: str, steps: int) -> None:
    """Atomically write a portable inference and warm-start checkpoint."""
    _save_atomic(path, {
        "version": 1,
        "model_config": asdict(model.config),
        "model_state": model.state_dict(),
        "phase": phase,
        "steps": steps,
    })


def _load_model(payload: dict, device: str | torch.device) -> Transformer:
    model = Transformer(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    return model.to(device)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> Transformer:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("unsupported checkpoint format")
    return _load_model(payload, device)


def save_training_state(
    path: str | Path,
    model: Transformer,
    *,
    phase: str,
    steps: int,
    signature: str,
    trainer_state: dict,
) -> None:
    """Save a restart point between complete optimizer steps."""
    device = next(model.parameters()).device
    _save_atomic(path, {
        "version": 1,
        "kind": "training-state",
        "model_config": asdict(model.config),
        "model_state": model.state_dict(),
        "phase": phase,
        "steps": steps,
        "signature": signature,
        "trainer_state": trainer_state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    })


def load_training_state(
    path: str | Path, device: str | torch.device, *, phase: str, signature: str
) -> tuple[Transformer, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict) or payload.get("version") != 1
        or payload.get("kind") != "training-state"
    ):
        raise ValueError("unsupported training-state checkpoint")
    if payload["phase"] != phase or payload["signature"] != signature:
        raise ValueError("training-state phase or resolved configuration does not match")
    return _load_model(payload, device), payload


def restore_random_state(payload: dict, device: torch.device) -> None:
    torch.set_rng_state(payload["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"], device)
