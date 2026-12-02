"""Synthetic expert replay and masked supervised fine-tuning."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .environments.base import Environment, Task
from .environments.wrappers import FaultEpisode
from .model import Transformer
from .protocol import Protocol, Token


@dataclass(frozen=True)
class Demonstration:
    tokens: list[int]
    policy_mask: list[bool]


def build_demonstration(
    environment: Environment,
    task: Task,
    style: str,
    seed: int,
    protocol: Protocol | None = None,
) -> Demonstration:
    """Replay a teacher against a fresh sandbox and record its actual observations."""
    protocol = protocol or Protocol()
    episode = environment.start(task, seed)
    if style == "retry":
        fault = random.Random(seed).choice(("ERR", "TOUT"))
        episode = FaultEpisode(episode, seed, first_status=fault)
    tokens = protocol.prompt(task.prompt)
    mask = [False] * len(tokens)
    answered = False
    for kind, text in environment.expert(task, style):
        if answered:
            raise ValueError("expert emitted an event after its answer")
        if kind not in {"think", "call", "answer"}:
            raise ValueError(f"unknown expert event {kind!r}")
        frame = protocol.frame(kind, text)
        tokens.extend(frame)
        mask.extend([True] * len(frame))
        if kind == "call":
            result = episode.call(text)
            observation = protocol.observation(result.status, result.text)
            tokens.extend(observation)
            mask.extend([False] * len(observation))
        elif kind == "answer":
            score = episode.finish(text)
            if not score.success:
                raise ValueError(f"expert style {style!r} failed to solve its task")
            answered = True
    if not answered:
        raise ValueError("expert must end with an answer")
    return Demonstration(tokens, mask)


def supervised_loss(model: Transformer, demonstrations: Sequence[Demonstration]) -> torch.Tensor:
    """Predict expert actions from their prefixes, including injected context."""
    if not demonstrations:
        raise ValueError("supervised loss needs at least one demonstration")
    length = max(len(example.tokens) for example in demonstrations)
    if length > model.config.max_seq_len:
        raise ValueError(f"expert sequence length {length} exceeds model context {model.config.max_seq_len}")
    device = next(model.parameters()).device
    tokens = torch.full((len(demonstrations), length), Token.PAD, dtype=torch.long)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for row, example in enumerate(demonstrations):
        tokens[row, :len(example.tokens)] = torch.tensor(example.tokens, dtype=torch.long)
        mask[row, :len(example.policy_mask)] = torch.tensor(example.policy_mask)
    tokens, mask = tokens.to(device), mask.to(device)
    logits = model(tokens[:, :-1]).logits
    return F.cross_entropy(logits[mask[:, 1:]].float(), tokens[:, 1:][mask[:, 1:]])
