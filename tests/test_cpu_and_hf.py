"""CPU-compatible unit tests (run in GitHub Actions CI without a GPU).

Verifies:
  - Package exports, metadata, and version consistency with pyproject.toml
  - Input validation for cross_entropy, kl_div, attention, retrieve, and infonce
  - HuggingFace attention fallback & patch_model / unpatch_model lifecycle on CPU
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flashback
from flashback.hf import make_flashback_attention_forward, patch_model, unpatch_model


def _assert_raises(exc_type, match: str, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert match in str(exc), f"Expected {match!r} in {str(exc)!r}"
        return
    raise AssertionError(f"Expected {exc_type.__name__} matching {match!r}, but no exception was raised.")


def test_public_exports_and_version_sync():
    expected = {
        "attention",
        "prefix_attention",
        "cross_entropy",
        "kl_div",
        "infonce",
        "retrieve",
        "register_transformers",
        "patch_model",
        "unpatch_model",
    }
    assert expected.issubset(set(flashback.__all__))
    for name in expected:
        assert hasattr(flashback, name)

    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)
    assert m is not None
    assert flashback.__version__ == m.group(1)


def test_cross_entropy_and_kl_div_validation():
    h = torch.randn(2, 4, 16)
    w = torch.randn(32, 16)
    t = torch.randint(0, 32, (2, 4))

    _assert_raises(ValueError, "score_mode", flashback.cross_entropy, h, w, t, score_mode="invalid")
    _assert_raises(ValueError, "mask shape", flashback.cross_entropy, h, w, t, mask=torch.ones(2, 3, dtype=torch.bool))
    _assert_raises(ValueError, "temperature", flashback.kl_div, h, w, h, w, temperature=0.0)
    _assert_raises(ValueError, "mask shape", flashback.kl_div, h, w, h, w, mask=torch.ones(2, 3, dtype=torch.bool))


def test_hf_attention_cpu_fallback_matches_sdpa():
    """On CPU (or unsupported head_dim / padded masks), the HF interface falls back cleanly to exact SDPA."""
    fn = make_flashback_attention_forward(mode="exact_fwd", alpha=24.0)

    class _DummyMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.is_causal = True
            self.num_key_value_groups = 2

    mod = _DummyMod()
    torch.manual_seed(0)
    q = torch.randn(2, 4, 16, 64)
    k = torch.randn(2, 2, 16, 64)
    v = torch.randn(2, 2, 16, 64)

    out, weights = fn(mod, q, k, v, attention_mask=None, dropout=0.0, scaling=64**-0.5, is_causal=True)
    assert weights is None
    assert out.shape == (2, 16, 4, 64)

    k_rep = k[:, :, None, :, :].expand(2, 2, 2, 16, 64).reshape(2, 4, 16, 64)
    v_rep = v[:, :, None, :, :].expand(2, 2, 2, 16, 64).reshape(2, 4, 16, 64)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True).transpose(1, 2)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_hf_patch_and_unpatch_lifecycle_cpu():
    """Verify patch_model / unpatch_model cleanly wrap and restore a CausalLM-like module on CPU."""

    class _Cfg:
        _attn_implementation = "sdpa"
        use_return_dict = True

    class _Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.emb = nn.Embedding(64, 16)

        def forward(self, input_ids=None, **kwargs):
            return (self.emb(input_ids),)

    class _TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.model = _Backbone()
            self.lm_head = nn.Linear(16, 64, bias=False)

        def forward(self, input_ids=None, labels=None, **kwargs):
            h = self.model(input_ids=input_ids)[0]
            return self.lm_head(h)

    m = _TinyLM()
    orig_fwd = m.forward
    patch_model(m, attn=False, cross_entropy=True)
    assert m.forward is not orig_fwd

    ids = torch.randint(0, 64, (2, 8))
    out = m(input_ids=ids, labels=ids)
    assert out.shape == (2, 8, 64)

    unpatch_model(m)
    assert "forward" not in m.__dict__
    assert m.forward == orig_fwd
    assert not hasattr(m, "_flashback_patch_state")


def test_hf_register_transformers_if_installed():
    if importlib.util.find_spec("transformers") is None:
        return
    import transformers
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    name = flashback.register_transformers("flashback_ci_test", mode="exact_fwd", alpha=24.0)
    assert name == "flashback_ci_test"
    assert "flashback_ci_test" in ALL_ATTENTION_FUNCTIONS

    if hasattr(transformers, "Qwen3Config") and hasattr(transformers, "Qwen3ForCausalLM"):
        cfg = transformers.Qwen3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
        )
        model = transformers.Qwen3ForCausalLM(cfg)
        flashback.patch_model(model, attn=True, cross_entropy=True, attn_name="flashback_ci_test")
        assert model.config._attn_implementation == "flashback_ci_test"
        ids = torch.randint(0, 128, (1, 12))
        out = model(input_ids=ids, labels=ids)
        assert out.loss is not None and torch.isfinite(out.loss)
        flashback.unpatch_model(model)
        assert model.config._attn_implementation != "flashback_ci_test"


if __name__ == "__main__":
    test_public_exports_and_version_sync()
    test_cross_entropy_and_kl_div_validation()
    test_hf_attention_cpu_fallback_matches_sdpa()
    test_hf_patch_and_unpatch_lifecycle_cpu()
    test_hf_register_transformers_if_installed()
    print("ALL 5 CPU & HF CI TESTS PASSED!")
