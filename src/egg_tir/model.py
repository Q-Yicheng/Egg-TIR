"""A compact decoder-only policy with a row-addressed inference cache."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .protocol import COMPACT_VOCAB_SIZE, VOCAB_SIZE


def autocast_context(device: torch.device | str, precision: str) -> AbstractContextManager:
    """Keep parameters and optimizer state in FP32 while casting supported operators."""
    device = torch.device(device)
    if precision == "fp32":
        return nullcontext()
    if precision == "bf16" and device.type in {"cpu", "cuda"}:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    raise ValueError(f"Unsupported precision {precision!r} on {device}")


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 96
    n_layers: int = 3
    n_heads: int = 4
    ff_dim: int = 256
    max_seq_len: int = 768
    vocab_size: int = VOCAB_SIZE
    value_head: bool = True
    rope_theta: float = 10_000.0

    def __post_init__(self) -> None:
        sizes = (self.dim, self.n_layers, self.n_heads, self.ff_dim, self.max_seq_len, self.vocab_size)
        if min(sizes) < 1 or self.dim % (2 * self.n_heads):
            raise ValueError("Model sizes must be positive and head width must be even")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")

    @classmethod
    def tiny(cls) -> ModelConfig:
        return cls(dim=32, n_layers=2, n_heads=4, ff_dim=64, max_seq_len=512)

    @classmethod
    def gpu(cls) -> ModelConfig:
        return cls(dim=256, n_layers=6, n_heads=8, ff_dim=704, max_seq_len=1024)

    @classmethod
    def l40s(cls) -> ModelConfig:
        return cls(dim=512, n_layers=8, n_heads=8, ff_dim=1344, max_seq_len=1024, vocab_size=COMPACT_VOCAB_SIZE)


@dataclass(frozen=True)
class PolicyOutput:
    logits: Tensor
    values: Tensor


@dataclass
class KVCache:
    keys: list[Tensor]
    values: list[Tensor]
    lengths: list[int]

    @property
    def capacity(self) -> int:
        return self.keys[0].shape[1]

    @property
    def allocated_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in (*self.keys, *self.values))


@dataclass(frozen=True)
class _CacheUpdate:
    rows: Tensor | None
    write_rows: Tensor
    write_positions: Tensor
    source: tuple[Tensor, Tensor] | None
    key_width: int
    mask: Tensor | None
    is_causal: bool


class _RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        source = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        scale = source.square().mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        return (source * scale).to(x.dtype) * self.weight


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    left, right = x[..., ::2], x[..., 1::2]
    return torch.stack((left * cos - right * sin, left * sin + right * cos), dim=-1).flatten(-2)


class _Layer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.dim // config.n_heads
        self.attention_norm = _RMSNorm(config.dim)
        self.qkv = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.attention_out = nn.Linear(config.dim, config.dim, bias=False)
        self.mlp_norm = _RMSNorm(config.dim)
        self.mlp_in = nn.Linear(config.dim, 2 * config.ff_dim, bias=False)
        self.mlp_out = nn.Linear(config.ff_dim, config.dim, bias=False)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        update: _CacheUpdate | None = None,
        keys: Tensor | None = None,
        values: Tensor | None = None,
    ) -> Tensor:
        batch, time, dim = x.shape
        qkv = self.qkv(self.attention_norm(x)).reshape(batch, time, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.transpose(1, 3).unbind(dim=2)
        q = _rotate(q, cos.to(q.dtype), sin.to(q.dtype))
        k = _rotate(k, cos.to(k.dtype), sin.to(k.dtype))
        if update is None:
            attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            assert keys is not None and values is not None
            destination = (update.write_rows, update.write_positions)
            if update.source is None:
                keys[destination] = k.squeeze(2).to(keys.dtype)
                values[destination] = v.squeeze(2).to(values.dtype)
            else:
                keys[destination] = k.transpose(1, 2)[update.source].to(keys.dtype)
                values[destination] = v.transpose(1, 2)[update.source].to(values.dtype)
            k = keys[:, :update.key_width]
            v = values[:, :update.key_width]
            if update.rows is not None:
                k = k.index_select(0, update.rows)
                v = v.index_select(0, update.rows)
            k = k.transpose(1, 2).to(q.dtype)
            v = v.transpose(1, 2).to(q.dtype)
            attention = F.scaled_dot_product_attention(q, k, v, attn_mask=update.mask, is_causal=update.is_causal)
        x = x + self.attention_out(attention.transpose(1, 2).reshape(batch, time, dim))
        gate, features = self.mlp_in(self.mlp_norm(x)).chunk(2, dim=-1)
        return x + self.mlp_out(F.silu(gate) * features)


class Transformer(nn.Module):
    """Causal policy and optional state-value critic sharing a Transformer trunk."""

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(_Layer(config) for _ in range(config.n_layers))
        self.output_norm = _RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.value_head = nn.Linear(config.dim, 1) if config.value_head else None
        self.apply(self._init_weights)
        self.lm_head.weight = self.embedding.weight

        head_dim = config.dim // config.n_heads
        inverse_freq = config.rope_theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(config.max_seq_len, dtype=torch.float32), inverse_freq)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def _output(self, x: Tensor) -> PolicyOutput:
        hidden = self.output_norm(x)
        # Actor and critic heads stay in parameter precision under autocast.
        # Quantizing the logits can magnify small cache/replay differences on a trained policy.
        device_type = hidden.device.type
        context = torch.autocast(device_type=device_type, enabled=False) if device_type in {"cpu", "cuda"} else nullcontext()
        with context:
            logits = self.lm_head(hidden.to(self.lm_head.weight.dtype))
            if self.value_head is None:
                values = hidden.new_zeros(hidden.shape[:2])
            else:
                values = self.value_head(hidden.to(self.value_head.weight.dtype)).squeeze(-1)
        return PolicyOutput(logits, values)

    def forward(self, input_ids: Tensor) -> PolicyOutput:
        """Score a full sequence. Right padding is safe under causal attention."""
        time = input_ids.shape[1]
        if not 1 <= time <= self.config.max_seq_len:
            raise ValueError("Input length is outside model context")
        x = self.embedding(input_ids)
        cos = self.rope_cos[:time][None, None]
        sin = self.rope_sin[:time][None, None]
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self._output(x)

    def new_cache(self, batch_size: int, *, capacity: int | None = None, dtype: torch.dtype | None = None) -> KVCache:
        """Allocate distinct key/value storage and a write cursor for each batch row."""
        if batch_size < 1:
            raise ValueError("Cache batch size must be positive")
        config = self.config
        capacity = config.max_seq_len if capacity is None else capacity
        if not 1 <= capacity <= config.max_seq_len:
            raise ValueError("Cache capacity must fit model context")
        shape = (batch_size, capacity, config.n_heads, config.dim // config.n_heads)
        keys = [self.embedding.weight.new_zeros(shape, dtype=dtype) for _ in self.layers]
        values = [torch.zeros_like(key) for key in keys]
        return KVCache(keys, values, [0] * batch_size)

    @torch.no_grad()
    def forward_cached(
        self,
        input_ids: Tensor,
        cache: KVCache,
        *,
        rows: Sequence[int] | None = None,
        lengths: Sequence[int] | None = None,
    ) -> PolicyOutput:
        """Append right-padded chunks to selected rows and return per-input-position scores."""
        batch, time = input_ids.shape
        rows = list(range(batch)) if rows is None else list(rows)
        lengths = [time] * batch if lengths is None else list(lengths)
        if not batch or len(rows) != batch or len(set(rows)) != batch or len(lengths) != batch:
            raise ValueError("Provide one distinct row and one valid length per chunk")
        if any(row < 0 or row >= len(cache.lengths) for row in rows):
            raise ValueError("Cache row is out of range")
        if any(length < 1 or length > time for length in lengths):
            raise ValueError("Chunk lengths must be within the input width")
        starts = [cache.lengths[row] for row in rows]
        final_lengths = [start + length for start, length in zip(starts, lengths)]
        key_width = max(final_lengths)
        if key_width > cache.capacity:
            raise ValueError("Chunk exceeds model context or cache capacity")

        row_ids, start_ids, length_ids = input_ids.new_tensor([rows, starts, lengths])
        is_causal = False
        mask = None
        if time == 1:
            positions = start_ids[:, None]
            write_rows, write_positions = row_ids, start_ids
            source = None
            if min(final_lengths) != key_width:
                mask = torch.arange(key_width, device=input_ids.device) <= positions[:, None, :, None]
        else:
            offsets = torch.arange(time, device=input_ids.device)
            positions = start_ids[:, None] + offsets
            positions = positions.masked_fill(offsets >= length_ids[:, None], 0)
            source_rows = input_ids.new_tensor([row for row, length in enumerate(lengths) for _ in range(length)])
            source_positions = input_ids.new_tensor([offset for length in lengths for offset in range(length)])
            source = (source_rows, source_positions)
            write_rows, write_positions = row_ids[source_rows], positions[source]
            is_causal = max(starts) == 0 and min(lengths) == time
            if not is_causal:
                mask = torch.arange(key_width, device=input_ids.device) <= positions[:, None, :, None]
        update = _CacheUpdate(
            rows=None if rows == list(range(len(cache.lengths))) else row_ids,
            write_rows=write_rows,
            write_positions=write_positions,
            source=source,
            key_width=key_width,
            mask=mask,
            is_causal=is_causal,
        )
        cos = self.rope_cos[positions][:, None]
        sin = self.rope_sin[positions][:, None]
        x = self.embedding(input_ids)
        for layer, keys, values in zip(self.layers, cache.keys, cache.values):
            x = layer(x, cos, sin, update, keys, values)
        for row, length in zip(rows, final_lengths):
            cache.lengths[row] = length
        return self._output(x)
