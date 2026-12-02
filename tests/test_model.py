from dataclasses import replace

import pytest
import torch

from egg_tir.model import ModelConfig, Transformer


def test_cached_ragged_chunks_match_full_forward_with_nonconsecutive_rows():
    torch.manual_seed(4)
    model = Transformer(replace(ModelConfig.tiny(), max_seq_len=12)).eval()
    tokens = torch.randint(model.config.vocab_size, (3, 8))
    cache = model.new_cache(3)
    full = model(tokens)

    first = model.forward_cached(tokens[:, :3], cache, lengths=[2, 3, 1])
    for row, width in enumerate([2, 3, 1]):
        torch.testing.assert_close(first.logits[row, :width], full.logits[row, :width], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(first.values[row, :width], full.values[row, :width], atol=2e-6, rtol=1e-5)

    second = model.forward_cached(torch.stack((tokens[2, 1:6], tokens[0, 2:7])), cache, rows=[2, 0], lengths=[5, 1])
    torch.testing.assert_close(second.logits[0, :5], full.logits[2, 1:6], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(second.logits[1, :1], full.logits[0, 2:3], atol=2e-6, rtol=1e-5)
    assert cache.lengths == [3, 3, 6]

    third = model.forward_cached(tokens[[1, 0], 3:], cache, rows=[1, 0])
    torch.testing.assert_close(third.logits, full.logits[[1, 0], 3:], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(third.values, full.values[[1, 0], 3:], atol=2e-6, rtol=1e-5)
    assert cache.lengths == [8, 8, 6]


def test_context_and_cache_inputs_are_validated():
    model = Transformer(replace(ModelConfig.tiny(), max_seq_len=4, value_head=False))
    cache = model.new_cache(2)
    two_tokens = torch.tensor([[1, 11], [1, 12]])
    with pytest.raises(ValueError, match="distinct row"):
        model.forward_cached(two_tokens, cache, rows=[0, 0])
    with pytest.raises(ValueError, match="Chunk lengths"):
        model.forward_cached(two_tokens, cache, lengths=[0, 2])
    output = model.forward_cached(two_tokens, cache)
    assert not output.values.any()
    with pytest.raises(ValueError, match="exceeds model context"):
        model.forward_cached(torch.tensor([[1, 11, 12]]), cache, rows=[0])
    assert cache.lengths == [2, 2]


def test_cache_capacity_and_memory_match_requested_precision():
    model = Transformer(ModelConfig.tiny())
    cache = model.new_cache(3, capacity=5, dtype=torch.bfloat16)
    assert cache.capacity == 5
    assert cache.keys[0].dtype == torch.bfloat16
    assert cache.allocated_bytes == 2 * model.config.n_layers * 3 * 5 * model.config.dim * 2
    with pytest.raises(ValueError, match="cache capacity"):
        model.forward_cached(torch.ones(1, 6, dtype=torch.long), cache, rows=[1])
