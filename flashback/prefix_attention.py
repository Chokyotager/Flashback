"""Flashback Shared-Prefix Group Attention (`prefix_attention`):
Designed for long-prompt GRPO / Dr. GRPO / agentic RLVR / tree-structured rollouts where
`G` completions of length `C` share one common prompt prefix of length `P`.

Instead of duplicating the prefix `G` times into `[B*G, H, P+C, D]` (wasting Gx prefix FLOPs
and Gx prefix KV VRAM), `prefix_attention`:
  1. Runs causal Flashback attention on the shared prefix `[B, H, P, D]` ONCE.
  2. Folds all `G` completion queries `[B, G, H_q, C, D]` -> `[B, H_q, G*C, D]` and attends
     against the SINGLE shared prefix KV `[B, H_kv, P, D]` (zero KV duplication!) in parallel
     with causal self-attention on each completion `[B*G, H, C, D]`, merging both via the
     exact online log-sum-exp identity:
       w_pre = sigmoid(ln(2) * (lse_pre - lse_loc))
       O_comp = w_pre * O_pre + (1 - w_pre) * O_loc
  3. Backpropagates through the merged exact `Lse_comp` and `D_comp` using Flashback's
     zero-atomic Block-HT kernels to return strictly unbiased gradients for ALL 6 inputs:
     `(dq_prefix, dk_prefix, dv_prefix, dq_comp, dk_comp, dv_comp)` (with `0.0000` bias in
     `mode="exact_fwd"`, and `O(eps^2)` Fwd+Bwd acceleration in `mode="sparse_fwd"`).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import triton

from flashback.attention import (
    _LOG2_E,
    _build_valid_and_struct_masks,
    _compact_w_mat,
    _compute_noncausal_anchor,
    _fb_attn_bwd_dkv_kernel,
    _fb_attn_bwd_dq_kernel,
    _fb_attn_bwd_preprocess_kernel,
    _fb_attn_fwd_exact_kernel,
    _fb_attn_fwd_sparse_dist_kernel,
    _fb_attn_fwd_struct_kernel,
    _select_sparse_fwd_blocks,
)

_LN_2 = 0.6931471805599453


def _merge_lse_and_out(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact log2-space merge of two attention branches `(o_a, lse_a)` and `(o_b, lse_b)`.

    Returns `(o_merged, lse_merged_log2, w_a)` where `w_a` is the softmax weight of branch A.
    """
    diff = (lse_a - lse_b) * _LN_2
    w_a = torch.sigmoid(diff)  # exact: Z_a / (Z_a + Z_b)
    o_merged = (w_a.unsqueeze(-1) * o_a.float() + (1.0 - w_a).unsqueeze(-1) * o_b.float()).to(o_a.dtype)
    m = torch.maximum(lse_a, lse_b)
    lse_merged = m + torch.log2(torch.exp2(lse_a - m) + torch.exp2(lse_b - m))
    return o_merged, lse_merged, w_a


def _run_exact_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    is_causal: bool,
    blk: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H_q, T_q, D = q.shape
    H_kv, T_kv = k.shape[1], k.shape[2]
    nb_q = (T_q + blk - 1) // blk
    nb_kv = (T_kv + blk - 1) // blk
    dev = q.device
    stages = 1 if (D >= 256 or (D >= 128 and q.dtype == torch.float32)) else 2
    warps = 4 if D <= 128 else 8

    out = torch.empty_like(q)
    lse = torch.empty((B, H_q, T_q), dtype=torch.float32, device=dev)
    blk_score = torch.zeros((B, H_q, nb_q, nb_kv), dtype=torch.float32, device=dev)
    if is_causal:
        anc = torch.empty((1, 1, 1), dtype=torch.int32, device=dev)
    else:
        anc = _compute_noncausal_anchor(q, k, blk)

    _fb_attn_fwd_exact_kernel[(nb_q, B * H_q)](
        q, k, v, out, lse, blk_score, anc,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        blk_score.stride(0), blk_score.stride(1), blk_score.stride(2), blk_score.stride(3),
        anc.stride(0), anc.stride(1), anc.stride(2),
        H_q, H_kv, T_q, T_kv, nb_kv,
        sm_scale,
        IS_CAUSAL=is_causal,
        BLOCK_M=blk,
        BLOCK_N=blk,
        HEAD_DIM=D,
        num_warps=warps,
        num_stages=stages,
    )
    return out, lse, blk_score, anc


def _run_sparse_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    is_causal: bool,
    blk: int,
    tau: float,
    m_cold: int,
    use_ht: bool,
    generator: Optional[torch.Generator],
    extra_lse_nat_blk: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run True-Z_struct + Cumulant sparse forward; optionally include `extra_lse_nat_blk` (from local branch)."""
    B, H_q, T_q, D = q.shape
    H_kv, T_kv = k.shape[1], k.shape[2]
    nb_q = (T_q + blk - 1) // blk
    nb_kv = (T_kv + blk - 1) // blk
    same_len = T_q == T_kv
    dev = q.device
    stages = 1 if (D >= 256 or (D >= 128 and q.dtype == torch.float32)) else 2
    warps = 4 if D <= 128 else 8

    anc = torch.empty((1, 1, 1), dtype=torch.int32, device=dev) if is_causal else _compute_noncausal_anchor(q, k, blk)
    o_st = torch.empty((B, H_q, T_q, D), dtype=torch.float32, device=dev)
    m_st = torch.empty((B, H_q, T_q), dtype=torch.float32, device=dev)
    l_st = torch.empty((B, H_q, T_q), dtype=torch.float32, device=dev)
    lse_st_blk = torch.empty((B, H_q, nb_q), dtype=torch.float32, device=dev)

    _fb_attn_fwd_struct_kernel[(nb_q, B * H_q)](
        q, k, v, o_st, m_st, l_st, lse_st_blk, anc,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o_st.stride(0), o_st.stride(1), o_st.stride(2), o_st.stride(3),
        m_st.stride(0), m_st.stride(1), m_st.stride(2),
        lse_st_blk.stride(0), lse_st_blk.stride(1), lse_st_blk.stride(2),
        anc.stride(0), anc.stride(1), anc.stride(2),
        H_q, H_kv, T_q, T_kv, nb_kv,
        sm_scale,
        IS_CAUSAL=is_causal,
        SAME_LEN=same_len,
        BLOCK_M=blk,
        BLOCK_N=blk,
        HEAD_DIM=D,
        num_warps=warps,
        num_stages=stages,
    )

    # If a local completion branch already supplies exact mass, raise anchor LSE to log(Z_st + Z_loc)
    # so blocks that are tiny relative to the local completion are skipped immediately!
    if extra_lse_nat_blk is not None:
        m_comb = torch.maximum(lse_st_blk, extra_lse_nat_blk)
        lse_screen = m_comb + torch.log(torch.exp(lse_st_blk - m_comb) + torch.exp(extra_lse_nat_blk - m_comb))
    else:
        lse_screen = lse_st_blk

    w_dist, w_full = _select_sparse_fwd_blocks(
        q, k, lse_screen, sm_scale, blk, is_causal, same_len, None if is_causal else anc,
        tau, m_cold, use_ht, generator=generator,
    )
    d_row_idx, d_row_w, d_row_cnt, _, _, _ = _compact_w_mat(w_dist, is_causal=is_causal, do_cols=False)

    out = torch.empty_like(q)
    lse = torch.empty((B, H_q, T_q), dtype=torch.float32, device=dev)
    _fb_attn_fwd_sparse_dist_kernel[(nb_q, B * H_q)](
        q, k, v, o_st, m_st, l_st, out, lse,
        d_row_idx, d_row_w, d_row_cnt,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o_st.stride(0), o_st.stride(1), o_st.stride(2), o_st.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        m_st.stride(0), m_st.stride(1), m_st.stride(2),
        d_row_idx.stride(0), d_row_idx.stride(1), d_row_idx.stride(2),
        d_row_cnt.stride(0), d_row_cnt.stride(1),
        H_q, H_kv, T_q, T_kv,
        sm_scale,
        BLOCK_M=blk,
        BLOCK_N=blk,
        HEAD_DIM=D,
        num_warps=warps,
        num_stages=stages,
    )
    return out, lse, w_full


def _run_bwd_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    w_mat: torch.Tensor,
    sm_scale: float,
    is_causal: bool,
    use_cv: bool,
    blk: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H_q, T_q, D = q.shape
    H_kv, T_kv = k.shape[1], k.shape[2]
    nb_q = (T_q + blk - 1) // blk
    nb_kv = (T_kv + blk - 1) // blk
    dev = q.device

    row_idx, row_w, row_cnt, col_idx, col_w, col_cnt = _compact_w_mat(
        w_mat, is_causal=is_causal, do_cols=True
    )
    k_mean = k.float().mean(dim=2).contiguous() if use_cv else torch.empty((B, H_kv, D), dtype=torch.float32, device=dev)

    bwd_stages = 1 if (D >= 256 or (D >= 128 and q.dtype == torch.float32)) else 2
    bwd_warps = 4 if D <= 128 else 8

    dq = torch.empty_like(q)
    _fb_attn_bwd_dq_kernel[(nb_q, B * H_q)](
        q, k, v, do, lse, delta, k_mean, dq,
        row_idx, row_w, row_cnt,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        k_mean.stride(0), k_mean.stride(1), k_mean.stride(2),
        row_idx.stride(0), row_idx.stride(1), row_idx.stride(2),
        H_q, H_kv, T_q, T_kv, nb_q,
        sm_scale,
        IS_CAUSAL=is_causal,
        USE_KMEAN_CV=use_cv,
        BLOCK_M=blk,
        SUB_N=32,
        HEAD_DIM=D,
        num_warps=bwd_warps,
        num_stages=bwd_stages,
    )

    dk_q = torch.empty((B, H_q, T_kv, D), dtype=k.dtype, device=dev)
    dv_q = torch.empty((B, H_q, T_kv, D), dtype=v.dtype, device=dev)
    _fb_attn_bwd_dkv_kernel[(nb_kv, B * H_q)](
        q, k, v, do, lse, delta, dk_q, dv_q,
        col_idx, col_w, col_cnt,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        dk_q.stride(0), dk_q.stride(1), dk_q.stride(2), dk_q.stride(3),
        col_idx.stride(0), col_idx.stride(1), col_idx.stride(2),
        H_q, H_kv, T_q, T_kv, nb_kv,
        sm_scale,
        IS_CAUSAL=is_causal,
        SUB_M=32,
        BLOCK_N=blk,
        HEAD_DIM=D,
        num_warps=bwd_warps,
        num_stages=bwd_stages,
    )

    if H_q != H_kv:
        g = H_q // H_kv
        dk = dk_q.view(B, H_kv, g, T_kv, D).sum(dim=2, dtype=torch.float32).to(k.dtype)
        dv = dv_q.view(B, H_kv, g, T_kv, D).sum(dim=2, dtype=torch.float32).to(v.dtype)
    else:
        dk, dv = dk_q, dv_q
    return dq, dk, dv


class _FlashbackPrefixAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_prefix: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        q_comp: torch.Tensor,
        k_comp: torch.Tensor,
        v_comp: torch.Tensor,
        sm_scale: float,
        mode: str,
        alpha: float,
        pi_min: float,
        tau: float,
        m_cold: int,
        use_ht_fwd: bool,
        use_kmean_cv: bool,
        seed: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_prefix = q_prefix.contiguous()
        k_prefix = k_prefix.contiguous()
        v_prefix = v_prefix.contiguous()
        q_comp = q_comp.contiguous()
        k_comp = k_comp.contiguous()
        v_comp = v_comp.contiguous()

        B, H_q, P, D = q_prefix.shape
        H_kv = k_prefix.shape[1]
        _, G_roll, _, C, _ = q_comp.shape
        assert D in (32, 64, 128, 256), f"Unsupported head_dim={D}."
        assert H_q % H_kv == 0

        blk = 64
        dev = q_prefix.device
        gen = None
        if seed >= 0:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed)

        # Reshape completions cleanly:
        #   - For local causal self-attention: [B*G, H, C, D]
        #   - For shared-prefix cross-attention: fold G into query length -> [B, H_q, G*C, D]
        q_loc = q_comp.reshape(B * G_roll, H_q, C, D)
        k_loc = k_comp.reshape(B * G_roll, H_kv, C, D)
        v_loc = v_comp.reshape(B * G_roll, H_kv, C, D)
        q_cross = q_comp.transpose(1, 2).reshape(B, H_q, G_roll * C, D).contiguous()

        if mode == "exact_fwd":
            # 1. Prefix causal self-attention (computed ONCE, not G times!)
            o_prefix, lse_prefix, sc_prefix, _ = _run_exact_fwd(
                q_prefix, k_prefix, v_prefix, sm_scale, is_causal=True, blk=blk
            )
            # 2. Completion local causal self-attention
            o_loc, lse_loc, sc_loc, _ = _run_exact_fwd(
                q_loc, k_loc, v_loc, sm_scale, is_causal=True, blk=blk
            )
            # 3. Completion -> shared prefix cross-attention (zero prefix KV duplication!)
            o_cross, lse_cross, sc_cross, anc_cross = _run_exact_fwd(
                q_cross, k_prefix, v_prefix, sm_scale, is_causal=False, blk=blk
            )

            # 4. Exact log-sum-exp merge of cross-prefix + local completion
            o_cross_5d = o_cross.view(B, H_q, G_roll, C, D).transpose(1, 2)
            lse_cross_4d = lse_cross.view(B, H_q, G_roll, C).transpose(1, 2)
            o_loc_5d = o_loc.view(B, G_roll, H_q, C, D)
            lse_loc_4d = lse_loc.view(B, G_roll, H_q, C)

            o_comp, lse_comp_4d, w_pre_4d = _merge_lse_and_out(o_cross_5d, lse_cross_4d, o_loc_5d, lse_loc_4d)
            o_comp = o_comp.contiguous()

            # Weight cross-prefix & local block scores by actual merged branch weights!
            # (Still provable upper bounds: p_full = w_branch * p_branch -> strictly 0.0000 bias!)
            w_pre_flat = w_pre_4d.transpose(1, 2).reshape(B, H_q, G_roll * C)
            nb_gc = (G_roll * C + blk - 1) // blk
            if nb_gc * blk > G_roll * C:
                w_pre_p = torch.nn.functional.pad(w_pre_flat, (0, nb_gc * blk - G_roll * C))
            else:
                w_pre_p = w_pre_flat
            w_pre_blk = w_pre_p.view(B, H_q, nb_gc, blk).amax(dim=-1, keepdim=True)
            sc_cross_adj = sc_cross * w_pre_blk

            w_loc_flat = (1.0 - w_pre_4d).reshape(B * G_roll, H_q, C)
            nb_c = (C + blk - 1) // blk
            if nb_c * blk > C:
                w_loc_p = torch.nn.functional.pad(w_loc_flat, (0, nb_c * blk - C))
            else:
                w_loc_p = w_loc_flat
            w_loc_blk = w_loc_p.view(B * G_roll, H_q, nb_c, blk).amax(dim=-1, keepdim=True)
            sc_loc_adj = sc_loc * w_loc_blk

            ctx.save_for_backward(
                q_prefix, k_prefix, v_prefix, o_prefix, lse_prefix, sc_prefix,
                q_comp, k_comp, v_comp, o_comp, lse_comp_4d.contiguous(),
                sc_cross_adj, anc_cross, sc_loc_adj,
            )
            ctx.is_sparse_fwd = False

        elif mode == "sparse_fwd":
            # 1. Prefix causal self-attention (ONCE)
            o_prefix, lse_prefix, w_prefix = _run_sparse_fwd(
                q_prefix, k_prefix, v_prefix, sm_scale, is_causal=True, blk=blk,
                tau=tau, m_cold=m_cold, use_ht=use_ht_fwd, generator=gen,
            )
            # 2. Completion local causal self-attention FIRST -> gives exact local LSE to tighten prefix screening!
            o_loc, lse_loc, w_loc = _run_sparse_fwd(
                q_loc, k_loc, v_loc, sm_scale, is_causal=True, blk=blk,
                tau=tau, m_cold=m_cold, use_ht=use_ht_fwd, generator=gen,
            )
            # Compute block-mean local LSE in natural log for [B, H_q, nb_gc]
            lse_loc_flat = lse_loc.view(B, G_roll, H_q, C).transpose(1, 2).reshape(B, H_q, G_roll * C) * _LN_2
            nb_gc = (G_roll * C + blk - 1) // blk
            if nb_gc * blk > G_roll * C:
                llp = torch.nn.functional.pad(lse_loc_flat, (0, nb_gc * blk - G_roll * C), value=-40.0)
            else:
                llp = lse_loc_flat
            extra_lse_nat_blk = llp.view(B, H_q, nb_gc, blk).mean(dim=-1)

            # 3. Completion -> shared prefix sparse cross-attention (aware of local completion mass!)
            o_cross, lse_cross, w_cross = _run_sparse_fwd(
                q_cross, k_prefix, v_prefix, sm_scale, is_causal=False, blk=blk,
                tau=tau, m_cold=m_cold, use_ht=use_ht_fwd, generator=gen,
                extra_lse_nat_blk=extra_lse_nat_blk,
            )

            o_cross_5d = o_cross.view(B, H_q, G_roll, C, D).transpose(1, 2)
            lse_cross_4d = lse_cross.view(B, H_q, G_roll, C).transpose(1, 2)
            o_loc_5d = o_loc.view(B, G_roll, H_q, C, D)
            lse_loc_4d = lse_loc.view(B, G_roll, H_q, C)

            o_comp, lse_comp_4d, _ = _merge_lse_and_out(o_cross_5d, lse_cross_4d, o_loc_5d, lse_loc_4d)
            o_comp = o_comp.contiguous()

            dummy_anc = torch.empty((1, 1, 1), dtype=torch.int32, device=dev)
            ctx.save_for_backward(
                q_prefix, k_prefix, v_prefix, o_prefix, lse_prefix, w_prefix,
                q_comp, k_comp, v_comp, o_comp, lse_comp_4d.contiguous(),
                w_cross, dummy_anc, w_loc,
            )
            ctx.is_sparse_fwd = True
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'exact_fwd' or 'sparse_fwd'.")

        ctx.sm_scale = sm_scale
        ctx.alpha = alpha
        ctx.pi_min = pi_min
        ctx.use_kmean_cv = use_kmean_cv
        ctx.seed = seed
        ctx.blk = blk
        return o_prefix, o_comp

    @staticmethod
    def backward(ctx, do_prefix: Optional[torch.Tensor], do_comp: Optional[torch.Tensor]):
        (
            q_prefix, k_prefix, v_prefix, o_prefix, lse_prefix, aux_prefix,
            q_comp, k_comp, v_comp, o_comp, lse_comp_4d,
            aux_cross, anc_cross, aux_loc,
        ) = ctx.saved_tensors

        B, H_q, P, D = q_prefix.shape
        H_kv = k_prefix.shape[1]
        _, G_roll, _, C, _ = q_comp.shape
        blk = ctx.blk
        dev = q_prefix.device
        nb_p = (P + blk - 1) // blk
        nb_c = (C + blk - 1) // blk
        nb_gc = (G_roll * C + blk - 1) // blk

        gen = None
        if ctx.seed >= 0:
            gen = torch.Generator(device=dev)
            gen.manual_seed(ctx.seed + 10000)

        # --- 1. Prefix self-attention backward (skip completely if do_prefix is None!) ---
        if do_prefix is not None:
            do_p = do_prefix.contiguous()
            delta_p = torch.empty((B, H_q, P), dtype=torch.float32, device=dev)
            _fb_attn_bwd_preprocess_kernel[(nb_p, B * H_q)](
                o_prefix, do_p, delta_p,
                o_prefix.stride(0), o_prefix.stride(1), o_prefix.stride(2), o_prefix.stride(3),
                delta_p.stride(0), delta_p.stride(1), delta_p.stride(2),
                H_q, P, BLOCK_M=blk, HEAD_DIM=D, num_warps=4,
            )
            if ctx.is_sparse_fwd:
                w_p = aux_prefix
            else:
                valid_p, struct_p = _build_valid_and_struct_masks(nb_p, nb_p, True, True, None, B, H_q, dev)
                pi_p = (ctx.alpha * aux_prefix).clamp(min=ctx.pi_min, max=1.0)
                pi_p = torch.where(struct_p, torch.ones_like(pi_p), pi_p)
                pi_p = torch.where(valid_p, pi_p, torch.zeros_like(pi_p))
                keep_p = valid_p & (torch.rand(pi_p.shape, device=dev, generator=gen) < pi_p)
                w_p = torch.where(keep_p, 1.0 / pi_p.clamp(min=1e-6), torch.zeros_like(pi_p))

            dq_prefix, dk_prefix, dv_prefix = _run_bwd_pair(
                q_prefix, k_prefix, v_prefix, do_p, lse_prefix, delta_p, w_p,
                ctx.sm_scale, is_causal=True, use_cv=(ctx.use_kmean_cv and not ctx.is_sparse_fwd), blk=blk,
            )
        else:
            dq_prefix = torch.zeros_like(q_prefix)
            dk_prefix = torch.zeros_like(k_prefix)
            dv_prefix = torch.zeros_like(v_prefix)

        # --- 2. Completion backward (merged exact Lse_comp & D_comp!) ---
        if do_comp is not None:
            do_c = do_comp.contiguous()
            # Preprocess merged D_comp [B, G, H_q, C]
            o_c_flat = o_comp.reshape(B * G_roll, H_q, C, D)
            do_c_flat = do_c.reshape(B * G_roll, H_q, C, D)
            delta_c_flat = torch.empty((B * G_roll, H_q, C), dtype=torch.float32, device=dev)
            _fb_attn_bwd_preprocess_kernel[(nb_c, B * G_roll * H_q)](
                o_c_flat, do_c_flat, delta_c_flat,
                o_c_flat.stride(0), o_c_flat.stride(1), o_c_flat.stride(2), o_c_flat.stride(3),
                delta_c_flat.stride(0), delta_c_flat.stride(1), delta_c_flat.stride(2),
                H_q, C, BLOCK_M=blk, HEAD_DIM=D, num_warps=4,
            )

            # 2a. Completion -> Shared Prefix cross-attention backward (adds into dk_prefix, dv_prefix!)
            q_cross = q_comp.transpose(1, 2).reshape(B, H_q, G_roll * C, D).contiguous()
            do_cross = do_c.transpose(1, 2).reshape(B, H_q, G_roll * C, D).contiguous()
            lse_cross_m = lse_comp_4d.transpose(1, 2).reshape(B, H_q, G_roll * C).contiguous()
            delta_cross_m = delta_c_flat.view(B, G_roll, H_q, C).transpose(1, 2).reshape(B, H_q, G_roll * C).contiguous()

            if ctx.is_sparse_fwd:
                w_cr = aux_cross
            else:
                valid_cr, struct_cr = _build_valid_and_struct_masks(
                    nb_gc, nb_p, False, False, anc_cross, B, H_q, dev
                )
                pi_cr = (ctx.alpha * aux_cross).clamp(min=ctx.pi_min, max=1.0)
                pi_cr = torch.where(struct_cr, torch.ones_like(pi_cr), pi_cr)
                keep_cr = torch.rand(pi_cr.shape, device=dev, generator=gen) < pi_cr
                w_cr = torch.where(keep_cr, 1.0 / pi_cr.clamp(min=1e-6), torch.zeros_like(pi_cr))

            # Note: use_cv=False on split cross/local branches (sum dS = 0 only across BOTH branches combined!)
            dq_cr, dk_p_add, dv_p_add = _run_bwd_pair(
                q_cross, k_prefix, v_prefix, do_cross, lse_cross_m, delta_cross_m, w_cr,
                ctx.sm_scale, is_causal=False, use_cv=False, blk=blk,
            )
            dk_prefix = (dk_prefix.float() + dk_p_add.float()).to(k_prefix.dtype)
            dv_prefix = (dv_prefix.float() + dv_p_add.float()).to(v_prefix.dtype)

            # 2b. Completion local causal self-attention backward
            q_loc = q_comp.reshape(B * G_roll, H_q, C, D)
            k_loc = k_comp.reshape(B * G_roll, H_kv, C, D)
            v_loc = v_comp.reshape(B * G_roll, H_kv, C, D)
            lse_loc_m = lse_comp_4d.reshape(B * G_roll, H_q, C).contiguous()

            if ctx.is_sparse_fwd:
                w_lo = aux_loc
            else:
                valid_lo, struct_lo = _build_valid_and_struct_masks(
                    nb_c, nb_c, True, True, None, B * G_roll, H_q, dev
                )
                pi_lo = (ctx.alpha * aux_loc).clamp(min=ctx.pi_min, max=1.0)
                pi_lo = torch.where(struct_lo, torch.ones_like(pi_lo), pi_lo)
                pi_lo = torch.where(valid_lo, pi_lo, torch.zeros_like(pi_lo))
                keep_lo = valid_lo & (torch.rand(pi_lo.shape, device=dev, generator=gen) < pi_lo)
                w_lo = torch.where(keep_lo, 1.0 / pi_lo.clamp(min=1e-6), torch.zeros_like(pi_lo))

            dq_lo, dk_lo, dv_lo = _run_bwd_pair(
                q_loc, k_loc, v_loc, do_c_flat, lse_loc_m, delta_c_flat, w_lo,
                ctx.sm_scale, is_causal=True, use_cv=False, blk=blk,
            )

            dq_cr_5d = dq_cr.view(B, H_q, G_roll, C, D).transpose(1, 2)
            dq_comp = (dq_cr_5d.float() + dq_lo.view(B, G_roll, H_q, C, D).float()).to(q_comp.dtype).contiguous()
            dk_comp = dk_lo.view(B, G_roll, H_kv, C, D).contiguous()
            dv_comp = dv_lo.view(B, G_roll, H_kv, C, D).contiguous()
        else:
            dq_comp = torch.zeros_like(q_comp)
            dk_comp = torch.zeros_like(k_comp)
            dv_comp = torch.zeros_like(v_comp)

        return (
            dq_prefix, dk_prefix, dv_prefix,
            dq_comp, dk_comp, dv_comp,
            None, None, None, None, None, None, None, None, None,
        )


def prefix_attention(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_comp: torch.Tensor,
    k_comp: torch.Tensor,
    v_comp: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    mode: str = "exact_fwd",
    alpha: float = 24.0,
    pi_min: float = 0.02,
    tau: float = 0.95,
    m_cold: int = 2,
    use_ht_fwd: bool = True,
    use_kmean_cv: bool = True,
    seed: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shared-Prefix Group Attention for GRPO / Dr. GRPO / agentic RLVR (`G` rollouts per prompt).

    Computes the exact equivalent of concatenating `[prefix, comp_g]` for each rollout `g in 0..G-1`,
    without ever duplicating the shared prefix KV `G` times, and stacks Flashback's Block-HT /
    `sparse_fwd` acceleration on top.

    Args:
        q_prefix: `[B, H_q, P, D]` shared prompt queries.
        k_prefix, v_prefix: `[B, H_kv, P, D]` shared prompt keys/values.
        q_comp: `[B, G, H_q, C, D]` completion queries for `G` rollouts per prompt.
        k_comp, v_comp: `[B, G, H_kv, C, D]` completion keys/values.
        sm_scale: Softmax scale (defaults to `1 / sqrt(D)`).
        mode: `"exact_fwd"` (strictly `0.0000` bias on all 6 gradients) or `"sparse_fwd"` (`O(eps^2)` Fwd & Bwd).
        alpha, pi_min: Block-OptHT parameters for `exact_fwd`.
        tau, m_cold, use_ht_fwd: Online cumulant stopping + HT cold parameters for `sparse_fwd`.
        use_kmean_cv: Unbiased key-centroid control variate on the self-contained prefix attention.
        seed: Optional deterministic RNG seed (`>= 0` for reproducible tests; `-1` = fast GPU RNG).

    Returns:
        `(o_prefix, o_comp)` with shapes `[B, H_q, P, D]` and `[B, G, H_q, C, D]`.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q_prefix.shape[-1])
    return _FlashbackPrefixAttentionFn.apply(
        q_prefix, k_prefix, v_prefix, q_comp, k_comp, v_comp,
        sm_scale, mode, alpha, pi_min, tau, m_cold, use_ht_fwd, use_kmean_cv, seed,
    )
