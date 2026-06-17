"""
Tests for nanochat/gpt.py — GPT model components.

Run: python -m pytest tests/test_gpt.py -v

Tests focus on pure functions and config logic that don't require a GPU.
"""

import math
import pytest
import torch

from nanochat.gpt import (
    GPTConfig,
    GPT,
    norm,
    has_ve,
    apply_rotary_emb,
    Linear,
    MLP,
    Block,
    CausalSelfAttention,
)


# ---------------------------------------------------------------------------
# GPTConfig
# ---------------------------------------------------------------------------

class TestGPTConfig:
    def test_defaults(self):
        c = GPTConfig()
        assert c.sequence_len == 2048
        assert c.vocab_size == 32768
        assert c.n_layer == 12
        assert c.n_head == 6
        assert c.n_kv_head == 6
        assert c.n_embd == 768
        assert c.window_pattern == "SSSL"

    def test_custom(self):
        c = GPTConfig(n_layer=4, n_head=2, n_kv_head=2, n_embd=128)
        assert c.n_layer == 4
        assert c.n_head == 2
        assert c.n_embd == 128


# ---------------------------------------------------------------------------
# norm (RMS norm)
# ---------------------------------------------------------------------------

class TestNorm:
    def test_output_shape(self):
        x = torch.randn(2, 8, 64)
        y = norm(x)
        assert y.shape == x.shape

    def test_unit_rms(self):
        # After RMS norm the root-mean-square along the last dim should be ~1
        x = torch.randn(4, 16, 128)
        y = norm(x)
        rms = (y ** 2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


# ---------------------------------------------------------------------------
# has_ve (value embedding layer predicate)
# ---------------------------------------------------------------------------

class TestHasVE:
    def test_even_layers_12(self):
        # n_layer=12, last layer=11 (odd), so has_ve(i, 12) is True when i%2 == 1
        assert has_ve(11, 12) is True  # last layer always included
        assert has_ve(0, 12) is False
        assert has_ve(1, 12) is True
        assert has_ve(2, 12) is False
        assert has_ve(3, 12) is True

    def test_odd_layers_3(self):
        # n_layer=3, last layer=2 (even), so has_ve(i, 3) is True when i%2 == 0
        assert has_ve(2, 3) is True   # last layer
        assert has_ve(0, 3) is True
        assert has_ve(1, 3) is False


# ---------------------------------------------------------------------------
# apply_rotary_emb
# ---------------------------------------------------------------------------

class TestApplyRotaryEmb:
    def test_output_shape(self):
        B, T, H, D = 2, 16, 4, 32
        x = torch.randn(B, T, H, D)
        cos = torch.ones(1, T, 1, D // 2)
        sin = torch.zeros(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        assert y.shape == (B, T, H, D)

    def test_identity_rotation(self):
        # cos=1, sin=0 → identity rotation
        B, T, H, D = 1, 4, 2, 8
        x = torch.randn(B, T, H, D)
        cos = torch.ones(1, T, 1, D // 2)
        sin = torch.zeros(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        assert torch.allclose(y, x, atol=1e-6)

    def test_non_trivial_rotation(self):
        B, T, H, D = 1, 4, 2, 8
        x = torch.randn(B, T, H, D)
        cos = torch.randn(1, T, 1, D // 2)
        sin = torch.randn(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        # Output should not be identical to input in general
        assert not torch.allclose(y, x)


# ---------------------------------------------------------------------------
# Linear (dtype-casting linear layer)
# ---------------------------------------------------------------------------

class TestLinear:
    def test_forward_shape(self):
        lin = Linear(64, 128, bias=False)
        x = torch.randn(2, 8, 64)
        y = lin(x)
        assert y.shape == (2, 8, 128)

    def test_dtype_casting(self):
        lin = Linear(64, 32, bias=False)
        x = torch.randn(2, 4, 64, dtype=torch.float32)
        y = lin(x)
        assert y.dtype == torch.float32


# ---------------------------------------------------------------------------
# GPT._compute_window_sizes
# ---------------------------------------------------------------------------

class TestComputeWindowSizes:
    def test_all_long(self):
        config = GPTConfig(n_layer=4, window_pattern="L")
        with torch.device("meta"):
            model = GPT(config)
        ws = model.window_sizes
        assert len(ws) == 4
        # All should be (sequence_len, 0)
        for w in ws:
            assert w == (config.sequence_len, 0)

    def test_alternating_pattern(self):
        config = GPTConfig(n_layer=4, window_pattern="SL")
        with torch.device("meta"):
            model = GPT(config)
        ws = model.window_sizes
        assert len(ws) == 4
        # Last layer always long
        assert ws[-1] == (config.sequence_len, 0)
        # Layer 0 = S, Layer 1 = L, Layer 2 = S, Layer 3 = L (forced)
        assert ws[0][0] < config.sequence_len  # short window
        assert ws[1] == (config.sequence_len, 0)  # long

    def test_sssl_pattern(self):
        config = GPTConfig(n_layer=8, window_pattern="SSSL")
        with torch.device("meta"):
            model = GPT(config)
        ws = model.window_sizes
        assert len(ws) == 8
        # Last layer is always long
        assert ws[-1] == (config.sequence_len, 0)
        # Layers 0,1,2 are S; layer 3 is L; layers 4,5,6 are S; layer 7 is L
        for i in [0, 1, 2, 4, 5, 6]:
            assert ws[i][0] < config.sequence_len

    def test_invalid_pattern_raises(self):
        config = GPTConfig(n_layer=4, window_pattern="XY")
        with pytest.raises(AssertionError):
            with torch.device("meta"):
                GPT(config)


# ---------------------------------------------------------------------------
# GPT model init_weights and basic properties
# ---------------------------------------------------------------------------

class TestGPTModel:
    @pytest.fixture
    def small_model(self):
        config = GPTConfig(
            n_layer=2, n_head=2, n_kv_head=2, n_embd=64,
            vocab_size=256, sequence_len=64, window_pattern="L",
        )
        model = GPT(config)
        model.to(torch.device("cpu"))
        model.init_weights()
        return model

    def test_get_device(self, small_model):
        assert small_model.get_device() == torch.device("cpu")

    def test_num_scaling_params(self, small_model):
        counts = small_model.num_scaling_params()
        assert "total" in counts
        assert counts["total"] > 0
        assert counts["total"] == sum(p.numel() for p in small_model.parameters())

    def test_estimate_flops(self, small_model):
        flops = small_model.estimate_flops()
        assert flops > 0

    def test_resid_lambdas_init(self, small_model):
        # First layer should have higher resid_lambda than last
        rl = small_model.resid_lambdas.data
        assert rl[0] > rl[-1]

    def test_x0_lambdas_init(self, small_model):
        # First layer should have higher x0_lambda than last
        x0 = small_model.x0_lambdas.data
        assert x0[0] > x0[-1]


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class TestMLP:
    def test_forward_shape(self):
        config = GPTConfig(n_embd=64)
        mlp = MLP(config)
        x = torch.randn(2, 8, 64)
        y = mlp(x)
        assert y.shape == (2, 8, 64)


# ---------------------------------------------------------------------------
# GPT._precompute_rotary_embeddings
# ---------------------------------------------------------------------------

class TestPrecomputeRotary:
    def test_shape(self):
        config = GPTConfig(n_layer=2, n_head=2, n_kv_head=2, n_embd=64, vocab_size=256, sequence_len=32)
        model = GPT(config)
        model.to(torch.device("cpu"))
        model.init_weights()
        # cos and sin should have shape (1, rotary_seq_len, 1, head_dim//2)
        head_dim = config.n_embd // config.n_head
        assert model.cos.shape == (1, config.sequence_len * 10, 1, head_dim // 2)
        assert model.sin.shape == model.cos.shape
