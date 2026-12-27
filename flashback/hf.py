"""HuggingFace `transformers` drop-in integration for Flashback.

Provides two ergonomic entry points:
  1. `flashback.register_transformers(...)`:
     Registers a `"flashback"` attention backend in `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS`
     so any modern HuggingFace model (`Qwen3`, `Qwen2`, `Llama`, `Mistral`, etc.) can be loaded with:

         flashback.register_transformers()
         model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", attn_implementation="flashback")

  2. `flashback.patch_model(model, ...)` / `flashback.unpatch_model(model)`:
     Patches an already-instantiated HuggingFace `CausalLM` in-place to use both:
       - `flashback.attention` via `ALL_ATTENTION_FUNCTIONS` (falling back cleanly to PyTorch SDPA
         during `.generate()` single-token decode, padded 4D masks, CPU execution, or unsupported options).
       - `flashback.cross_entropy` directly on `backbone(...).last_hidden_state` when `labels` are
         passed, avoiding `[B, T, V]` logit materialisation.
"""
from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from flashback.attention import attention as flashback_attention
from flashback.cross_entropy import cross_entropy as flashback_cross_entropy

_SUPPORTED_HEAD_DIMS = (32, 64, 128, 256)


def _fallback_sdpa(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs: Any,
):
    try:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )
    except Exception:
        # Pure-PyTorch fallback if transformers' internal module layout differs
        q_len = query.shape[2]
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        causal = bool(q_len > 1 and attention_mask is None and causal)
        g = query.shape[1] // key.shape[1]
        if g > 1:
            b, hkv, t, d = key.shape
            key = key[:, :, None, :, :].expand(b, hkv, g, t, d).reshape(b, hkv * g, t, d)
            value = value[:, :, None, :, :].expand(b, hkv, g, t, d).reshape(b, hkv * g, t, d)
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout if module.training else 0.0,
            scale=scaling,
            is_causal=causal,
        )
        return out.transpose(1, 2).contiguous(), None


def make_flashback_attention_forward(
    *,
    mode: str = "exact_fwd",
    alpha: float = 24.0,
    pi_min: float = 0.02,
    tau: float = 0.95,
    m_cold: int = 2,
    use_ht_fwd: bool = True,
    use_kmean_cv: bool = True,
) -> Callable:
    """Create a HuggingFace `ALL_ATTENTION_FUNCTIONS`-compatible attention forward backed by Flashback."""

    def flashback_attention_forward(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        dropout: float = 0.0,
        scaling: Optional[float] = None,
        is_causal: Optional[bool] = None,
        **kwargs: Any,
    ):
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        q_len = query.shape[2]
        kv_len = key.shape[2]
        head_dim = query.shape[-1]

        can_use_flashback = (
            query.is_cuda
            and key.is_cuda
            and value.is_cuda
            and head_dim in _SUPPORTED_HEAD_DIMS
            and (query.shape[1] % key.shape[1] == 0)
            and attention_mask is None
            and (dropout == 0.0 or not module.training)
            and kwargs.get("softcap") is None
            and kwargs.get("sliding_window") is None
            and kwargs.get("position_bias") is None
            and not kwargs.get("output_attentions", False)
            and q_len > 1
            and (not causal or q_len == kv_len)
        )
        if not can_use_flashback:
            return _fallback_sdpa(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                is_causal=is_causal,
                **kwargs,
            )

        out = flashback_attention(
            query,
            key,
            value,
            is_causal=bool(causal),
            sm_scale=scaling,
            mode=mode,
            alpha=alpha,
            pi_min=pi_min,
            tau=tau,
            m_cold=m_cold,
            use_ht_fwd=use_ht_fwd,
            use_kmean_cv=use_kmean_cv,
        )
        return out.transpose(1, 2).contiguous(), None

    return flashback_attention_forward


def register_transformers(
    name: str = "flashback",
    *,
    mode: str = "exact_fwd",
    alpha: float = 24.0,
    pi_min: float = 0.02,
    tau: float = 0.95,
    m_cold: int = 2,
    use_ht_fwd: bool = True,
    use_kmean_cv: bool = True,
) -> str:
    """Register Flashback in HuggingFace `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS`.

    Returns:
        The registered attention implementation name (e.g. `"flashback"`).
    """
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `transformers` (>= 4.48) with `ALL_ATTENTION_FUNCTIONS` is required "
            "for `flashback.register_transformers()`."
        ) from exc

    fn = make_flashback_attention_forward(
        mode=mode,
        alpha=alpha,
        pi_min=pi_min,
        tau=tau,
        m_cold=m_cold,
        use_ht_fwd=use_ht_fwd,
        use_kmean_cv=use_kmean_cv,
    )
    ALL_ATTENTION_FUNCTIONS[name] = fn
    return name


def _find_backbone_and_lm_head(model: torch.nn.Module):
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not isinstance(lm_head, torch.nn.Linear):
        return None, None
    if lm_head.bias is not None:
        return None, None
    if getattr(getattr(model, "config", None), "final_logit_softcapping", None) is not None:
        return None, None
    for attr in ("model", "transformer"):
        backbone = getattr(model, attr, None)
        if isinstance(backbone, torch.nn.Module):
            return backbone, lm_head
    return None, None


def _set_attn_impl_recursive(model: torch.nn.Module, impl: str) -> list[tuple[Any, Any]]:
    saved: list[tuple[Any, Any]] = []
    seen: set[int] = set()
    for obj in [model, *model.modules()]:
        cfg = getattr(obj, "config", None)
        if cfg is not None and id(cfg) not in seen and hasattr(cfg, "_attn_implementation"):
            seen.add(id(cfg))
            saved.append((cfg, cfg._attn_implementation))
            cfg._attn_implementation = impl
    return saved


def patch_model(
    model: torch.nn.Module,
    *,
    attn: bool = True,
    cross_entropy: bool = True,
    attn_name: str = "flashback",
    mode: str = "exact_fwd",
    alpha: float = 24.0,
    pi_min: float = 0.02,
    tau: float = 0.95,
    m_cold: int = 2,
    use_ht_fwd: bool = True,
    use_kmean_cv: bool = True,
    ce_chunk_size: int = 1024,
    ce_alpha: float = 16.0,
    ce_beta: float = 1.0,
    ce_pi_min: float = 1.0 / 512.0,
    ce_score_mode: str = "p_sum",
    ignore_index: int = -100,
) -> torch.nn.Module:
    """Patch a HuggingFace `CausalLM` model in-place to use Flashback Attention and/or ExHT Cross-Entropy.

    - Attention is dispatched via HuggingFace's `ALL_ATTENTION_FUNCTIONS` (cleanly falling back to
      SDPA for `.generate()` decode, padded masks, or CPU tensors).
    - Cross-entropy intercepts `model(..., labels=labels)` on CUDA and computes the exact shifted
      LM-head loss via `flashback.cross_entropy` without materialising `[B, T, V]` logits.
      When `labels is None` or `return_logits=True`, the original `model.forward` runs unchanged.

    Use `flashback.unpatch_model(model)` to restore the original model state.
    """
    if hasattr(model, "_flashback_patch_state"):
        unpatch_model(model)

    state: dict[str, Any] = {"saved_configs": [], "patched_forward": False, "had_instance_forward": False, "orig_forward": None}

    if attn:
        register_transformers(
            name=attn_name,
            mode=mode,
            alpha=alpha,
            pi_min=pi_min,
            tau=tau,
            m_cold=m_cold,
            use_ht_fwd=use_ht_fwd,
            use_kmean_cv=use_kmean_cv,
        )
        state["saved_configs"] = _set_attn_impl_recursive(model, attn_name)

    if cross_entropy:
        backbone, lm_head = _find_backbone_and_lm_head(model)
        if backbone is not None and lm_head is not None:
            orig_forward = model.forward
            had_instance_forward = "forward" in model.__dict__
            state["patched_forward"] = True
            state["had_instance_forward"] = had_instance_forward
            state["orig_forward"] = model.__dict__["forward"] if had_instance_forward else None
            backbone_params = set(inspect.signature(backbone.forward).parameters.keys())
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in inspect.signature(backbone.forward).parameters.values()
            )

            @functools.wraps(orig_forward)
            def _flashback_causal_lm_forward(*args: Any, **kwargs: Any):
                return_logits = kwargs.pop("return_logits", False)
                labels = kwargs.get("labels", None)
                input_ids = args[0] if len(args) > 0 else kwargs.get("input_ids", None)
                inputs_embeds = kwargs.get("inputs_embeds", None)

                use_fb_ce = (
                    labels is not None
                    and not return_logits
                    and lm_head.weight.is_cuda
                    and (
                        (input_ids is not None and input_ids.is_cuda)
                        or (inputs_embeds is not None and inputs_embeds.is_cuda)
                    )
                )
                if not use_fb_ce:
                    return orig_forward(*args, **kwargs)

                call_kw = {
                    k: v for k, v in kwargs.items()
                    if k != "labels" and (accepts_var_kw or k in backbone_params)
                }
                if accepts_var_kw or "return_dict" in backbone_params:
                    call_kw["return_dict"] = True

                outputs = backbone(*args, **call_kw)
                hidden = outputs[0]  # [B, T, D]
                shift_hidden = hidden[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].to(device=hidden.device).contiguous()
                loss = flashback_cross_entropy(
                    shift_hidden,
                    lm_head.weight,
                    shift_labels,
                    chunk_size=ce_chunk_size,
                    alpha=ce_alpha,
                    beta=ce_beta,
                    pi_min=ce_pi_min,
                    score_mode=ce_score_mode,
                    ignore_index=ignore_index,
                )

                ret_dict = kwargs.get("return_dict", None)
                if ret_dict is False:
                    return (loss, None) + tuple(outputs[1:])

                from transformers.modeling_outputs import CausalLMOutputWithPast

                return CausalLMOutputWithPast(
                    loss=loss,
                    logits=None,
                    past_key_values=getattr(outputs, "past_key_values", None),
                    hidden_states=getattr(outputs, "hidden_states", None),
                    attentions=getattr(outputs, "attentions", None),
                )

            model.forward = _flashback_causal_lm_forward

    model._flashback_patch_state = state
    return model


def unpatch_model(model: torch.nn.Module) -> torch.nn.Module:
    """Restore a model previously patched with `flashback.patch_model`."""
    state = getattr(model, "_flashback_patch_state", None)
    if state is None:
        return model
    for cfg, orig_impl in state.get("saved_configs", []):
        cfg._attn_implementation = orig_impl
    if state.get("patched_forward"):
        if state.get("had_instance_forward"):
            model.forward = state["orig_forward"]
        else:
            model.__dict__.pop("forward", None)
    delattr(model, "_flashback_patch_state")
    return model
