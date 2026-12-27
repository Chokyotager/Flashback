"""Flashback Attention & Differentiable Memory Retrieval:
Optimised Triton tiled Attention supporting:
  - Causal self-attention (`is_causal=True`, LLMs)
  - Non-causal self-attention (`is_causal=False`, Video DiTs / bidirectional encoders)
  - Cross-attention & large-memory retrieval (`is_causal=False`, arbitrary `T_q != T_kv`, `retrieve()`)

Two modes:
  - mode="exact_fwd" (default, strictly unbiased: E[O]=O, E[dQ]=dQ, E[dK]=dK, E[dV]=dV):
      Exact tiled FlashAttention-2 forward with free log2-free anchor-relative block scores,
      GPU-only CSR compaction, and 32-token sub-tiled pipelined (`num_stages=2`) Block-HT
      backward with zero-cost unbiased key-centroid control variate.
  - mode="sparse_fwd" (long-context Fwd + Bwd, O(eps^2) bias):
      Computes structural anchor blocks first in SRAM, screens distant blocks at O(NB_q * NB_kv)
      cost via joint-variance Gaussian cumulant against exact anchor LSE, pulls minimal hot
      blocks to mass `tau`, and HT-samples `m_cold` cold blocks with `log(1/pi)` offset.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_LOG2_E = 1.4426950408889634


# ============================================================================
# 1. Exact Tiled FlashAttention-2 Forward (Causal + Non-Causal + Cross-Attn)
# ============================================================================

@triton.jit
def _fb_attn_fwd_exact_kernel(
    Q, K, V, Out, Lse, BlkScore, AnchorNb,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_lb, stride_lh, stride_lt,
    stride_sb, stride_sh, stride_sq, stride_sk,
    stride_ab, stride_ah, stride_aq,
    H_Q, H_KV, T_Q, T_KV, NB_KV,
    sm_scale,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    hkv = hq // (H_Q // H_KV)

    qk_scale = sm_scale * 1.4426950408889634

    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T_Q

    q_ptrs = Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    k_base = K + b * stride_kb + hkv * stride_kh
    v_base = V + b * stride_vb + hkv * stride_vh
    s_row_base = BlkScore + b * stride_sb + hq * stride_sh + qb * stride_sq
    inv_bm = 1.0 / BLOCK_M

    if IS_CAUSAL:
        # --- Causal Phase 1: Structural anchor blocks {qb (diag), qb-1 (prev), 0 (sink)} ---
        offs_n0 = qb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n0 = offs_n0 < T_KV
        k0 = tl.load(k_base + offs_n0[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n0[:, None], other=0.0)
        v0 = tl.load(v_base + offs_n0[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n0[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k0)) * qk_scale
        qk = tl.where((offs_m[:, None] >= offs_n0[None, :]) & mask_n0[None, :], qk, -float("inf"))
        m_i = tl.max(qk, 1)
        p = tl.math.exp2(qk - m_i[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(v0.dtype), v0)
        tl.store(s_row_base + qb * stride_sk, 1.0)

        if qb >= 1:
            nb_prev = qb - 1
            offs_n1 = nb_prev * BLOCK_N + tl.arange(0, BLOCK_N)
            k1 = tl.load(k_base + offs_n1[:, None] * stride_kt + offs_d[None, :] * stride_kd)
            v1 = tl.load(v_base + offs_n1[:, None] * stride_vt + offs_d[None, :] * stride_vd)
            qk = tl.dot(q, tl.trans(k1)) * qk_scale
            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v1.dtype), v1)
            m_i = m_new
            tl.store(s_row_base + nb_prev * stride_sk, 1.0)

        if qb >= 2:
            offs_n2 = tl.arange(0, BLOCK_N)
            k2 = tl.load(k_base + offs_n2[:, None] * stride_kt + offs_d[None, :] * stride_kd)
            v2 = tl.load(v_base + offs_n2[:, None] * stride_vt + offs_d[None, :] * stride_vd)
            qk = tl.dot(q, tl.trans(k2)) * qk_scale
            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v2.dtype), v2)
            m_i = m_new
            tl.store(s_row_base + 0 * stride_sk, 1.0)

        lse_anchor = m_i + tl.math.log2(tl.maximum(l_i, 1.0e-30))

        for nb in range(1, qb - 1):
            offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            kn = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
            vn = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd)
            qk = tl.dot(q, tl.trans(kn)) * qk_scale
            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_ij_shifted = tl.sum(p, 1)
            l_i = l_i * alpha + l_ij_shifted
            acc = acc * alpha[:, None] + tl.dot(p.to(vn.dtype), vn)
            m_i = m_new

            p_ub = tl.minimum(l_ij_shifted * tl.math.exp2(tl.minimum(m_new - lse_anchor, 20.0)), 1.0)
            p_ub = tl.where(mask_m, p_ub, 0.0)
            sc_l2 = tl.sqrt(tl.sum(p_ub * p_ub, 0) * inv_bm)
            tl.store(s_row_base + nb * stride_sk, sc_l2)
    else:
        # --- Non-Causal / Cross-Attention: visit pre-selected anchor block first ---
        anc = tl.load(AnchorNb + b * stride_ab + hq * stride_ah + qb * stride_aq)
        offs_na = anc * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_na = offs_na < T_KV
        ka = tl.load(k_base + offs_na[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_na[:, None], other=0.0)
        va = tl.load(v_base + offs_na[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_na[:, None], other=0.0)
        qk = tl.where(mask_na[None, :], tl.dot(q, tl.trans(ka)) * qk_scale, -float("inf"))
        m_i = tl.max(qk, 1)
        p = tl.math.exp2(qk - m_i[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(va.dtype), va)
        tl.store(s_row_base + anc * stride_sk, 1.0)

        lse_anchor = m_i + tl.math.log2(tl.maximum(l_i, 1.0e-30))

        for nb in range(0, NB_KV):
            if nb != anc:
                offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
                mask_n = offs_n < T_KV
                kn = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
                vn = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
                qk = tl.where(mask_n[None, :], tl.dot(q, tl.trans(kn)) * qk_scale, -float("inf"))
                m_ij = tl.max(qk, 1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
                l_ij_shifted = tl.sum(p, 1)
                l_i = l_i * alpha + l_ij_shifted
                acc = acc * alpha[:, None] + tl.dot(p.to(vn.dtype), vn)
                m_i = m_new

                lse_run = tl.maximum(lse_anchor, m_i + tl.math.log2(tl.maximum(l_i, 1.0e-30)))
                p_ub = tl.minimum(l_ij_shifted * tl.math.exp2(tl.minimum(m_new - lse_run, 20.0)), 1.0)
                p_ub = tl.where(mask_m, p_ub, 0.0)
                sc_l2 = tl.sqrt(tl.sum(p_ub * p_ub, 0) * inv_bm)
                tl.store(s_row_base + nb * stride_sk, sc_l2)

    l_safe = tl.maximum(l_i, 1.0e-30)
    out = acc / l_safe[:, None]
    lse_final = m_i + tl.math.log2(l_safe)

    o_ptrs = Out + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=mask_m[:, None])
    l_ptrs = Lse + b * stride_lb + hq * stride_lh + offs_m * stride_lt
    tl.store(l_ptrs, lse_final, mask=mask_m)


# ============================================================================
# 2. Structural-Anchor-Only Forward (for mode="sparse_fwd", Causal + Non-Causal)
# ============================================================================

@triton.jit
def _fb_attn_fwd_struct_kernel(
    Q, K, V, OSt, MSt, LSt, LseBlkMean, AnchorNb,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_mb, stride_mh, stride_mt,
    stride_lbb, stride_lbh, stride_lbq,
    stride_ab, stride_ah, stride_aq,
    H_Q, H_KV, T_Q, T_KV, NB_KV,
    sm_scale,
    IS_CAUSAL: tl.constexpr,
    SAME_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    hkv = hq // (H_Q // H_KV)
    qk_scale = sm_scale * 1.4426950408889634

    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T_Q
    q = tl.load(
        Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )
    k_base = K + b * stride_kb + hkv * stride_kh
    v_base = V + b * stride_vb + hkv * stride_vh

    if IS_CAUSAL:
        offs_n0 = qb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n0 = offs_n0 < T_KV
        k0 = tl.load(k_base + offs_n0[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n0[:, None], other=0.0)
        v0 = tl.load(v_base + offs_n0[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n0[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k0)) * qk_scale
        qk = tl.where((offs_m[:, None] >= offs_n0[None, :]) & mask_n0[None, :], qk, -float("inf"))
        m_i = tl.max(qk, 1)
        p = tl.math.exp2(qk - m_i[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(v0.dtype), v0)

        if qb >= 1:
            offs_n1 = (qb - 1) * BLOCK_N + tl.arange(0, BLOCK_N)
            k1 = tl.load(k_base + offs_n1[:, None] * stride_kt + offs_d[None, :] * stride_kd)
            v1 = tl.load(v_base + offs_n1[:, None] * stride_vt + offs_d[None, :] * stride_vd)
            qk = tl.dot(q, tl.trans(k1)) * qk_scale
            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v1.dtype), v1)
            m_i = m_new

        if qb >= 2:
            offs_n2 = tl.arange(0, BLOCK_N)
            k2 = tl.load(k_base + offs_n2[:, None] * stride_kt + offs_d[None, :] * stride_kd)
            v2 = tl.load(v_base + offs_n2[:, None] * stride_vt + offs_d[None, :] * stride_vd)
            qk = tl.dot(q, tl.trans(k2)) * qk_scale
            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v2.dtype), v2)
            m_i = m_new
    elif SAME_LEN:
        # Bidirectional self-attention anchor: local window {qb, qb-1, qb+1}
        offs_n0 = qb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n0 = offs_n0 < T_KV
        k0 = tl.load(k_base + offs_n0[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n0[:, None], other=0.0)
        v0 = tl.load(v_base + offs_n0[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n0[:, None], other=0.0)
        qk = tl.where(mask_n0[None, :], tl.dot(q, tl.trans(k0)) * qk_scale, -float("inf"))
        m_i = tl.max(qk, 1)
        p = tl.math.exp2(qk - m_i[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(v0.dtype), v0)

        if qb >= 1:
            offs_n1 = (qb - 1) * BLOCK_N + tl.arange(0, BLOCK_N)
            k1 = tl.load(k_base + offs_n1[:, None] * stride_kt + offs_d[None, :] * stride_kd)
            v1 = tl.load(v_base + offs_n1[:, None] * stride_vt + offs_d[None, :] * stride_vd)
            qk = tl.dot(q, tl.trans(k1)) * qk_scale
            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v1.dtype), v1)
            m_i = m_new

        if qb + 1 < NB_KV:
            offs_n2 = (qb + 1) * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n2 = offs_n2 < T_KV
            k2 = tl.load(k_base + offs_n2[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n2[:, None], other=0.0)
            v2 = tl.load(v_base + offs_n2[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n2[:, None], other=0.0)
            qk = tl.where(mask_n2[None, :], tl.dot(q, tl.trans(k2)) * qk_scale, -float("inf"))
            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v2.dtype), v2)
            m_i = m_new
    else:
        # Cross-attention / memory retrieval: pre-selected top-1 centroid anchor block
        anc = tl.load(AnchorNb + b * stride_ab + hq * stride_ah + qb * stride_aq)
        offs_na = anc * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_na = offs_na < T_KV
        ka = tl.load(k_base + offs_na[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_na[:, None], other=0.0)
        va = tl.load(v_base + offs_na[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_na[:, None], other=0.0)
        qk = tl.where(mask_na[None, :], tl.dot(q, tl.trans(ka)) * qk_scale, -float("inf"))
        m_i = tl.max(qk, 1)
        p = tl.math.exp2(qk - m_i[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(va.dtype), va)

    lse_nat = (m_i + tl.math.log2(tl.maximum(l_i, 1.0e-30))) * 0.6931471805599453
    cnt_valid = tl.sum(mask_m.to(tl.float32), 0)
    lse_mean = tl.sum(tl.where(mask_m, lse_nat, 0.0), 0) / tl.maximum(cnt_valid, 1.0)
    tl.store(LseBlkMean + b * stride_lbb + hq * stride_lbh + qb * stride_lbq, lse_mean)

    tl.store(
        OSt + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
        acc,
        mask=mask_m[:, None],
    )
    tl.store(MSt + b * stride_mb + hq * stride_mh + offs_m * stride_mt, m_i, mask=mask_m)
    tl.store(LSt + b * stride_mb + hq * stride_mh + offs_m * stride_mt, l_i, mask=mask_m)


# ============================================================================
# 3. Sparse Block-Indirect Distant Forward (continues from OSt, MSt, LSt)
# ============================================================================

@triton.jit
def _fb_attn_fwd_sparse_dist_kernel(
    Q, K, V, OSt, MSt, LSt, Out, Lse,
    DistIdx, DistW, DistCnt,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_osb, stride_osh, stride_ost, stride_osd,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_mb, stride_mh, stride_mt,
    stride_ibh, stride_iq, stride_ik,
    stride_cbh, stride_cq,
    H_Q, H_KV, T_Q, T_KV,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    hkv = hq // (H_Q // H_KV)
    qk_scale = sm_scale * 1.4426950408889634

    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T_Q

    acc = tl.load(
        OSt + b * stride_osb + hq * stride_osh + offs_m[:, None] * stride_ost + offs_d[None, :] * stride_osd,
        mask=mask_m[:, None],
        other=0.0,
    )
    m_i = tl.load(MSt + b * stride_mb + hq * stride_mh + offs_m * stride_mt, mask=mask_m, other=-float("inf"))
    l_i = tl.load(LSt + b * stride_mb + hq * stride_mh + offs_m * stride_mt, mask=mask_m, other=0.0)

    cnt = tl.load(DistCnt + bh * stride_cbh + qb * stride_cq)
    if cnt > 0:
        q = tl.load(
            Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        k_base = K + b * stride_kb + hkv * stride_kh
        v_base = V + b * stride_vb + hkv * stride_vh
        idx_base = DistIdx + bh * stride_ibh + qb * stride_iq
        w_base = DistW + bh * stride_ibh + qb * stride_iq

        for k_it in range(0, cnt):
            nb = tl.load(idx_base + k_it * stride_ik)
            w_b = tl.load(w_base + k_it * stride_ik)
            log2_w = tl.math.log2(tl.maximum(w_b, 1.0e-12))
            offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T_KV
            kn = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
            vn = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
            qk = tl.where(mask_n[None, :], tl.dot(q, tl.trans(kn)) * qk_scale + log2_w, -float("inf"))
            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(vn.dtype), vn)
            m_i = m_new

    l_safe = tl.maximum(l_i, 1.0e-30)
    out = acc / l_safe[:, None]
    lse_final = m_i + tl.math.log2(l_safe)

    tl.store(
        Out + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
        out.to(Out.dtype.element_ty),
        mask=mask_m[:, None],
    )
    tl.store(Lse + b * stride_mb + hq * stride_mh + offs_m * stride_mt, lse_final, mask=mask_m)


# ============================================================================
# 4. Zero-Sync GPU Block-List Compaction Kernel (Rectangular NB_Q x NB_KV)
# ============================================================================

@triton.jit
def _compact_block_mask_kernel(
    WMat,
    RowIdx, RowW, RowCnt,
    ColIdx, ColW, ColCnt,
    stride_wbh, stride_wq, stride_wk,
    stride_cbh, stride_ck, stride_cq,
    NB_Q, NB_KV,
    IS_CAUSAL: tl.constexpr,
    DO_COLS: tl.constexpr,
):
    i = tl.program_id(0)
    bh = tl.program_id(1)
    w_base = WMat + bh * stride_wbh

    if i < NB_Q:
        r_cnt = 0
        r_idx_base = RowIdx + bh * stride_wbh + i * stride_wq
        r_w_base = RowW + bh * stride_wbh + i * stride_wq
        nb_end = (i + 1) if IS_CAUSAL else NB_KV
        for nb in range(0, nb_end):
            w = tl.load(w_base + i * stride_wq + nb * stride_wk)
            if w > 0.0:
                tl.store(r_idx_base + r_cnt * stride_wk, nb)
                tl.store(r_w_base + r_cnt * stride_wk, w)
                r_cnt += 1
        tl.store(RowCnt + bh * NB_Q + i, r_cnt)

    if DO_COLS:
        if i < NB_KV:
            c_cnt = 0
            c_idx_base = ColIdx + bh * stride_cbh + i * stride_ck
            c_w_base = ColW + bh * stride_cbh + i * stride_ck
            qb_start = i if IS_CAUSAL else 0
            for qb in range(qb_start, NB_Q):
                w = tl.load(w_base + qb * stride_wq + i * stride_wk)
                if w > 0.0:
                    tl.store(c_idx_base + c_cnt * stride_cq, qb)
                    tl.store(c_w_base + c_cnt * stride_cq, w)
                    c_cnt += 1
            tl.store(ColCnt + bh * NB_KV + i, c_cnt)


# ============================================================================
# 5. Sub-Tiled (32-token) Pipelined Block-Indirect Zero-Atomic Backward Kernels
# ============================================================================

@triton.jit
def _fb_attn_bwd_preprocess_kernel(
    O, dO, D,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_db, stride_dh, stride_dt,
    H_Q, T_Q,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T_Q
    o = tl.load(
        O + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        dO + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, 1)
    tl.store(D + b * stride_db + hq * stride_dh + offs_m * stride_dt, delta, mask=mask_m)


@triton.jit
def _fb_attn_bwd_dq_kernel(
    Q, K, V, dO, Lse, D, KMean, dQ,
    RowIdx, RowW, RowCnt,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_lb, stride_lh, stride_lt,
    stride_mb, stride_mh, stride_md,
    stride_ibh, stride_iq, stride_ik,
    H_Q, H_KV, T_Q, T_KV, NB_Q,
    sm_scale,
    IS_CAUSAL: tl.constexpr,
    USE_KMEAN_CV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SUB_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    hkv = hq // (H_Q // H_KV)
    qk_scale = sm_scale * 1.4426950408889634

    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T_Q

    q = tl.load(Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    do = tl.load(dO + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    lse = tl.load(Lse + b * stride_lb + hq * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0)
    di = tl.load(D + b * stride_lb + hq * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0)

    k_base = K + b * stride_kb + hkv * stride_kh
    v_base = V + b * stride_vb + hkv * stride_vh

    cnt = tl.load(RowCnt + bh * NB_Q + qb)
    idx_base = RowIdx + bh * stride_ibh + qb * stride_iq
    w_base = RowW + bh * stride_ibh + qb * stride_iq

    dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    ds_row_sum = tl.zeros([BLOCK_M], dtype=tl.float32)

    for half_it in range(0, cnt * 2):
        k_it = half_it >> 1
        sub = half_it & 1
        nb = tl.load(idx_base + k_it * stride_ik)
        w_b = tl.load(w_base + k_it * stride_ik)
        offs_n = nb * BLOCK_M + sub * SUB_N + tl.arange(0, SUB_N)
        mask_n = offs_n < T_KV

        kn = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vn = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(kn)) * qk_scale
        if IS_CAUSAL:
            if nb == qb:
                qk = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :], qk, -float("inf"))
            else:
                qk = tl.where(mask_n[None, :], qk, -float("inf"))
        else:
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

        p_w = tl.math.exp2(qk - lse[:, None]) * w_b
        dp = tl.dot(do, tl.trans(vn))
        ds = p_w * (dp - di[:, None])
        dq_acc += tl.dot(ds.to(kn.dtype), kn)
        if USE_KMEAN_CV:
            ds_row_sum += tl.sum(ds, 1)

    if USE_KMEAN_CV:
        km = tl.load(KMean + b * stride_mb + hkv * stride_mh + offs_d * stride_md)
        dq_acc -= ds_row_sum[:, None] * km[None, :]

    dq_acc *= sm_scale
    tl.store(
        dQ + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
        dq_acc.to(dQ.dtype.element_ty),
        mask=mask_m[:, None],
    )


@triton.jit
def _fb_attn_bwd_dkv_kernel(
    Q, K, V, dO, Lse, D, dK_q, dV_q,
    ColIdx, ColW, ColCnt,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_lb, stride_lh, stride_lt,
    stride_dkb, stride_dkh, stride_dkt, stride_dkd,
    stride_cbh, stride_ck, stride_cq,
    H_Q, H_KV, T_Q, T_KV, NB_KV,
    sm_scale,
    IS_CAUSAL: tl.constexpr,
    SUB_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    nb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    hkv = hq // (H_Q // H_KV)
    qk_scale = sm_scale * 1.4426950408889634

    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < T_KV

    kn = tl.load(K + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    vn = tl.load(V + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)

    q_base = Q + b * stride_qb + hq * stride_qh
    do_base = dO + b * stride_qb + hq * stride_qh
    lse_base = Lse + b * stride_lb + hq * stride_lh
    d_base = D + b * stride_lb + hq * stride_lh

    cnt = tl.load(ColCnt + bh * NB_KV + nb)
    idx_base = ColIdx + bh * stride_cbh + nb * stride_ck
    w_base = ColW + bh * stride_cbh + nb * stride_ck

    dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    for half_it in range(0, cnt * 2):
        q_it = half_it >> 1
        sub = half_it & 1
        qb = tl.load(idx_base + q_it * stride_cq)
        w_b = tl.load(w_base + q_it * stride_cq)
        offs_m = qb * BLOCK_N + sub * SUB_M + tl.arange(0, SUB_M)
        mask_m = offs_m < T_Q

        q = tl.load(q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse = tl.load(lse_base + offs_m * stride_lt, mask=mask_m, other=0.0)
        di = tl.load(d_base + offs_m * stride_lt, mask=mask_m, other=0.0)

        qk_t = tl.dot(kn, tl.trans(q)) * qk_scale
        if IS_CAUSAL:
            if qb == nb:
                qk_t = tl.where((offs_m[None, :] >= offs_n[:, None]) & mask_m[None, :], qk_t, -float("inf"))
            else:
                qk_t = tl.where(mask_m[None, :], qk_t, -float("inf"))
        else:
            qk_t = tl.where(mask_m[None, :], qk_t, -float("inf"))

        p_t_w = tl.math.exp2(qk_t - lse[None, :]) * w_b
        dv_acc += tl.dot(p_t_w.to(do.dtype), do)
        dp_t = tl.dot(vn, tl.trans(do))
        ds_t = p_t_w * (dp_t - di[None, :])
        dk_acc += tl.dot(ds_t.to(q.dtype), q)

    dk_acc *= sm_scale
    tl.store(
        dK_q + b * stride_dkb + hq * stride_dkh + offs_n[:, None] * stride_dkt + offs_d[None, :] * stride_dkd,
        dk_acc.to(dK_q.dtype.element_ty),
        mask=mask_n[:, None],
    )
    tl.store(
        dV_q + b * stride_dkb + hq * stride_dkh + offs_n[:, None] * stride_dkt + offs_d[None, :] * stride_dkd,
        dv_acc.to(dV_q.dtype.element_ty),
        mask=mask_n[:, None],
    )


# ============================================================================
# 6. Helpers: GPU-Only Compaction, Anchor Selection & O(NB_Q*NB_KV) Screening
# ============================================================================

def _compact_w_mat(w_mat: torch.Tensor, is_causal: bool, do_cols: bool = True) -> Tuple[torch.Tensor, ...]:
    B, H, nb_q, nb_kv = w_mat.shape
    bh = B * H
    w_flat = w_mat.reshape(bh, nb_q, nb_kv).contiguous()
    dev = w_mat.device
    row_idx = torch.empty((bh, nb_q, nb_kv), dtype=torch.int32, device=dev)
    row_w = torch.empty((bh, nb_q, nb_kv), dtype=torch.float32, device=dev)
    row_cnt = torch.empty((bh, nb_q), dtype=torch.int32, device=dev)
    if do_cols:
        col_idx = torch.empty((bh, nb_kv, nb_q), dtype=torch.int32, device=dev)
        col_w = torch.empty((bh, nb_kv, nb_q), dtype=torch.float32, device=dev)
        col_cnt = torch.empty((bh, nb_kv), dtype=torch.int32, device=dev)
    else:
        col_idx = row_idx
        col_w = row_w
        col_cnt = row_cnt
    _compact_block_mask_kernel[(max(nb_q, nb_kv), bh)](
        w_flat,
        row_idx, row_w, row_cnt,
        col_idx, col_w, col_cnt,
        w_flat.stride(0), w_flat.stride(1), w_flat.stride(2),
        col_idx.stride(0), col_idx.stride(1), col_idx.stride(2),
        nb_q, nb_kv,
        IS_CAUSAL=is_causal,
        DO_COLS=do_cols,
        num_warps=2,
    )
    return row_idx, row_w, row_cnt, col_idx, col_w, col_cnt


def _compute_noncausal_anchor(q: torch.Tensor, k: torch.Tensor, blk: int) -> torch.Tensor:
    """Fast O(NB_Q * NB_KV) top-1 centroid anchor block per query block [B, H_q, NB_Q] (int32)."""
    B, H_q, T_q, D = q.shape
    H_kv, T_kv = k.shape[1], k.shape[2]
    G = H_q // H_kv
    nb_q = (T_q + blk - 1) // blk
    nb_kv = (T_kv + blk - 1) // blk

    q_p = torch.nn.functional.pad(q, (0, 0, 0, nb_q * blk - T_q)) if nb_q * blk > T_q else q
    k_p = torch.nn.functional.pad(k, (0, 0, 0, nb_kv * blk - T_kv)) if nb_kv * blk > T_kv else k
    q_bar = q_p.view(B, H_q, nb_q, blk, D).mean(dim=3, dtype=torch.float32)
    k_bar = k_p.view(B, H_kv, nb_kv, blk, D).mean(dim=3, dtype=torch.float32)
    if G > 1:
        k_bar = k_bar[:, :, None, :, :].expand(B, H_kv, G, nb_kv, D).reshape(B, H_q, nb_kv, D)
    sc = torch.matmul(q_bar, k_bar.transpose(-1, -2))  # [B, H_q, nb_q, nb_kv]
    return sc.argmax(dim=-1).to(torch.int32).contiguous()


def _build_valid_and_struct_masks(
    nb_q: int,
    nb_kv: int,
    is_causal: bool,
    same_len: bool,
    anchor_nb: Optional[torch.Tensor],
    B: int,
    H_q: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (valid_mask [1/B, 1/H_q, NB_Q, NB_KV], struct_mask [1/B, 1/H_q, NB_Q, NB_KV])."""
    if is_causal:
        valid = torch.tril(torch.ones((nb_q, nb_kv), dtype=torch.bool, device=device))
        struct = torch.zeros((nb_q, nb_kv), dtype=torch.bool, device=device)
        struct[:, 0] = True
        idx = torch.arange(nb_q, device=device)
        struct[idx, idx] = True
        if nb_q > 1:
            struct[idx[1:], idx[:-1]] = True
        struct &= valid
        return valid.view(1, 1, nb_q, nb_kv), struct.view(1, 1, nb_q, nb_kv)
    elif same_len:
        valid = torch.ones((1, 1, nb_q, nb_kv), dtype=torch.bool, device=device)
        struct = torch.zeros((nb_q, nb_kv), dtype=torch.bool, device=device)
        idx = torch.arange(nb_q, device=device)
        struct[idx, idx] = True
        if nb_q > 1:
            struct[idx[1:], idx[:-1]] = True
            struct[idx[:-1], idx[1:]] = True
        return valid, struct.view(1, 1, nb_q, nb_kv)
    else:
        valid = torch.ones((1, 1, nb_q, nb_kv), dtype=torch.bool, device=device)
        struct = torch.zeros((B, H_q, nb_q, nb_kv), dtype=torch.bool, device=device)
        assert anchor_nb is not None
        struct.scatter_(-1, anchor_nb.long().unsqueeze(-1), True)
        return valid, struct


def _select_sparse_fwd_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    lse_st_blk: torch.Tensor,
    sm_scale: float,
    blk: int,
    is_causal: bool,
    same_len: bool,
    anchor_nb: Optional[torch.Tensor],
    tau: float,
    m_cold: int,
    use_ht: bool,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(NB_Q * NB_KV) True-Z_struct + joint-variance Gaussian-cumulant online block selection."""
    B, H_q, T_q, D = q.shape
    H_kv, T_kv = k.shape[1], k.shape[2]
    G = H_q // H_kv
    nb_q = (T_q + blk - 1) // blk
    nb_kv = (T_kv + blk - 1) // blk
    dev = q.device

    valid, struct = _build_valid_and_struct_masks(nb_q, nb_kv, is_causal, same_len, anchor_nb, B, H_q, dev)
    dist_mask = valid & (~struct)
    if not dist_mask.any():
        w_dist = torch.zeros((B, H_q, nb_q, nb_kv), dtype=torch.float32, device=dev)
        w_full = struct.float().expand(B, H_q, nb_q, nb_kv).contiguous()
        return w_dist, w_full

    q_p = torch.nn.functional.pad(q, (0, 0, 0, nb_q * blk - T_q)) if nb_q * blk > T_q else q
    k_p = torch.nn.functional.pad(k, (0, 0, 0, nb_kv * blk - T_kv)) if nb_kv * blk > T_kv else k

    qb = q_p.view(B, H_q, nb_q, blk, D)
    q_bar = qb.mean(dim=3, dtype=torch.float32)
    q_bar_s = q_bar * sm_scale
    q_sq_bar = (qb.float() ** 2).mean(dim=3) * (sm_scale * sm_scale)

    kb = k_p.view(B, H_kv, nb_kv, blk, D)
    k_bar = kb.mean(dim=3, dtype=torch.float32)
    k_sq_bar = (kb.float() ** 2).mean(dim=3)
    if G > 1:
        k_bar = k_bar[:, :, None, :, :].expand(B, H_kv, G, nb_kv, D).reshape(B, H_q, nb_kv, D)
        k_sq_bar = k_sq_bar[:, :, None, :, :].expand(B, H_kv, G, nb_kv, D).reshape(B, H_q, nb_kv, D)

    z_bar = torch.matmul(q_bar_s, k_bar.transpose(-1, -2))
    z_vd = (
        torch.matmul(q_sq_bar, k_sq_bar.transpose(-1, -2))
        - torch.matmul(q_bar_s * q_bar_s, (k_bar * k_bar).transpose(-1, -2))
    ).clamp(min=0.0)

    log_r = (z_bar + (0.5 * z_vd).clamp(max=2.5) - lse_st_blk.unsqueeze(-1)).clamp(min=-40.0, max=10.0)
    z_ratio = torch.where(dist_mask, float(blk) * torch.exp(log_r), torch.zeros_like(log_r))

    tot_ratio = 1.0 + z_ratio.sum(dim=-1, keepdim=True)
    p_dist = z_ratio / tot_ratio
    p_st_mass = 1.0 / tot_ratio

    s_vals, s_idx = torch.sort(p_dist, dim=-1, descending=True)
    cum = p_st_mass + torch.cumsum(s_vals, dim=-1)
    prev = torch.cat([p_st_mass, cum[..., :-1]], dim=-1)
    need = (prev < tau) & (s_vals > 0.0)
    hot_dist = torch.zeros((B, H_q, nb_q, nb_kv), dtype=torch.bool, device=dev)
    hot_dist.scatter_(-1, s_idx, need)

    w_dist = hot_dist.float()

    if use_ht and m_cold > 0:
        cold = dist_mask & (~hot_dist)
        n_cold = cold.sum(dim=-1, keepdim=True).float()
        p_c = torch.where(cold, p_dist, torch.zeros_like(p_dist))
        p_c_sum = p_c.sum(dim=-1, keepdim=True)
        p_norm = torch.where(p_c_sum > 1e-12, p_c / p_c_sum.clamp(min=1e-12), 1.0 / n_cold.clamp(min=1.0))
        p_mix = 0.7 * p_norm + 0.3 / n_cold.clamp(min=1.0)
        pi_c = (float(m_cold) * p_mix).clamp(max=1.0)
        u = torch.rand(cold.shape, device=dev, generator=generator)
        keep_cold = cold & (u < pi_c)
        w_dist = torch.where(keep_cold, 1.0 / pi_c.clamp(min=1e-6), w_dist)

    w_full = torch.where(struct, torch.ones_like(w_dist), w_dist)
    return w_dist, w_full


# ============================================================================
# 7. Autograd Function & Public API (`attention`, `retrieve`)
# ============================================================================

class _FlashbackAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sm_scale: float,
        is_causal: bool,
        mode: str,
        alpha: float,
        pi_min: float,
        tau: float,
        m_cold: int,
        use_ht_fwd: bool,
        use_kmean_cv: bool,
        seed: int,
    ) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        B, H_q, T_q, D = q.shape
        H_kv, T_kv = k.shape[1], k.shape[2]
        assert D in (32, 64, 128, 256), f"Unsupported head_dim={D}; expected one of 32, 64, 128, 256."
        assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})."
        if is_causal:
            assert T_q == T_kv, f"is_causal=True requires T_q == T_kv, got {T_q} vs {T_kv}."

        blk = 64
        nb_q = (T_q + blk - 1) // blk
        nb_kv = (T_kv + blk - 1) // blk
        same_len = T_q == T_kv
        dev = q.device
        stages = 1 if (D >= 256 or (D >= 128 and q.dtype == torch.float32)) else 2
        warps = 4 if D <= 128 else 8

        out = torch.empty_like(q)
        lse = torch.empty((B, H_q, T_q), dtype=torch.float32, device=dev)

        anchor_nb: Optional[torch.Tensor] = None
        if not is_causal:
            anchor_nb = _compute_noncausal_anchor(q, k, blk)
            anc_tensor = anchor_nb
        else:
            anc_tensor = torch.empty((1, 1, 1), dtype=torch.int32, device=dev)

        if mode == "exact_fwd":
            blk_score = torch.zeros((B, H_q, nb_q, nb_kv), dtype=torch.float32, device=dev)
            _fb_attn_fwd_exact_kernel[(nb_q, B * H_q)](
                q, k, v, out, lse, blk_score, anc_tensor,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                blk_score.stride(0), blk_score.stride(1), blk_score.stride(2), blk_score.stride(3),
                anc_tensor.stride(0), anc_tensor.stride(1), anc_tensor.stride(2),
                H_q, H_kv, T_q, T_kv, nb_kv,
                sm_scale,
                IS_CAUSAL=is_causal,
                BLOCK_M=blk,
                BLOCK_N=blk,
                HEAD_DIM=D,
                num_warps=warps,
                num_stages=stages,
            )
            ctx.save_for_backward(q, k, v, out, lse, blk_score, anc_tensor)
            ctx.is_sparse_fwd = False
        elif mode == "sparse_fwd":
            o_st = torch.empty((B, H_q, T_q, D), dtype=torch.float32, device=dev)
            m_st = torch.empty((B, H_q, T_q), dtype=torch.float32, device=dev)
            l_st = torch.empty((B, H_q, T_q), dtype=torch.float32, device=dev)
            lse_st_blk = torch.empty((B, H_q, nb_q), dtype=torch.float32, device=dev)
            _fb_attn_fwd_struct_kernel[(nb_q, B * H_q)](
                q, k, v, o_st, m_st, l_st, lse_st_blk, anc_tensor,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                o_st.stride(0), o_st.stride(1), o_st.stride(2), o_st.stride(3),
                m_st.stride(0), m_st.stride(1), m_st.stride(2),
                lse_st_blk.stride(0), lse_st_blk.stride(1), lse_st_blk.stride(2),
                anc_tensor.stride(0), anc_tensor.stride(1), anc_tensor.stride(2),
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
            gen = None
            if seed >= 0:
                gen = torch.Generator(device=dev)
                gen.manual_seed(seed)
            w_dist, w_full = _select_sparse_fwd_blocks(
                q, k, lse_st_blk, sm_scale, blk, is_causal, same_len, anchor_nb, tau, m_cold, use_ht_fwd, generator=gen
            )
            d_row_idx, d_row_w, d_row_cnt, _, _, _ = _compact_w_mat(w_dist, is_causal=is_causal, do_cols=False)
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
            ctx.save_for_backward(q, k, v, out, lse, w_full, anc_tensor)
            ctx.is_sparse_fwd = True
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'exact_fwd' or 'sparse_fwd'.")

        ctx.sm_scale = sm_scale
        ctx.is_causal = is_causal
        ctx.same_len = same_len
        ctx.alpha = alpha
        ctx.pi_min = pi_min
        ctx.use_kmean_cv = use_kmean_cv
        ctx.seed = seed
        ctx.blk = blk
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, out, lse, aux, anc_tensor = ctx.saved_tensors
        do = do.contiguous()
        B, H_q, T_q, D = q.shape
        H_kv, T_kv = k.shape[1], k.shape[2]
        blk = ctx.blk
        nb_q = (T_q + blk - 1) // blk
        nb_kv = (T_kv + blk - 1) // blk
        dev = q.device

        delta = torch.empty((B, H_q, T_q), dtype=torch.float32, device=dev)
        _fb_attn_bwd_preprocess_kernel[(nb_q, B * H_q)](
            out, do, delta,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            delta.stride(0), delta.stride(1), delta.stride(2),
            H_q, T_q,
            BLOCK_M=blk,
            HEAD_DIM=D,
            num_warps=4,
        )

        if ctx.is_sparse_fwd:
            w_mat = aux
        else:
            blk_score = aux
            anchor_nb = None if ctx.is_causal else anc_tensor
            valid, struct = _build_valid_and_struct_masks(
                nb_q, nb_kv, ctx.is_causal, ctx.same_len, anchor_nb, B, H_q, dev
            )
            pi = (ctx.alpha * blk_score).clamp(min=ctx.pi_min, max=1.0)
            pi = torch.where(struct, torch.ones_like(pi), pi)
            pi = torch.where(valid, pi, torch.zeros_like(pi))
            gen = None
            if ctx.seed >= 0:
                gen = torch.Generator(device=dev)
                gen.manual_seed(ctx.seed)
            u = torch.rand(pi.shape, device=dev, generator=gen)
            keep = valid & (u < pi)
            w_mat = torch.where(keep, 1.0 / pi.clamp(min=1e-6), torch.zeros_like(pi))

        row_idx, row_w, row_cnt, col_idx, col_w, col_cnt = _compact_w_mat(
            w_mat, is_causal=ctx.is_causal, do_cols=True
        )

        use_cv = ctx.use_kmean_cv and (not ctx.is_sparse_fwd)
        if use_cv:
            k_mean = k.float().mean(dim=2).contiguous()
        else:
            k_mean = torch.empty((B, H_kv, D), dtype=torch.float32, device=dev)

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
            ctx.sm_scale,
            IS_CAUSAL=ctx.is_causal,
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
            ctx.sm_scale,
            IS_CAUSAL=ctx.is_causal,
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

        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = True,
    sm_scale: Optional[float] = None,
    mode: str = "exact_fwd",
    alpha: float = 24.0,
    pi_min: float = 0.02,
    tau: float = 0.95,
    m_cold: int = 2,
    use_ht_fwd: bool = True,
    use_kmean_cv: bool = True,
    seed: int = -1,
) -> torch.Tensor:
    """Flashback Attention (BF16/FP16/FP32, supports causal, non-causal/DiT, cross-attention, and GQA).

    Args:
        q: `[B, H_q, T_q, D]` query tensor on CUDA (`D in {32, 64, 128, 256}`).
        k: `[B, H_kv, T_kv, D]` key tensor on CUDA (`H_q` divisible by `H_kv`).
        v: `[B, H_kv, T_kv, D]` value tensor on CUDA.
        is_causal: `True` for causal LLM self-attention (`T_q == T_kv`), `False` for bidirectional
                   Video DiT self-attention or cross-attention (`T_q != T_kv`).
        sm_scale: Softmax scale (defaults to `1 / sqrt(D)`).
        mode: `"exact_fwd"` (exact forward + strictly unbiased Block-HT backward) or
              `"sparse_fwd"` (online anchor + cumulant stopping + HT cold Fwd & Bwd).
        alpha, pi_min: OptHT block selection parameters in `exact_fwd` mode.
        tau, m_cold, use_ht_fwd: Online stopping & HT cold parameters in `sparse_fwd` mode.
        use_kmean_cv: Subtract head key mean from `dQ` (zero-cost, strictly unbiased).
        seed: Optional deterministic RNG seed (`>= 0` for reproducible tests; `-1` = fast GPU RNG).
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return _FlashbackAttentionFn.apply(
        q, k, v, sm_scale, is_causal, mode, alpha, pi_min, tau, m_cold, use_ht_fwd, use_kmean_cv, seed
    )


def retrieve(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    mode: str = "exact_fwd",
    alpha: float = 24.0,
    pi_min: float = 0.02,
    tau: float = 0.95,
    m_cold: int = 2,
    use_ht_fwd: bool = True,
    seed: int = -1,
) -> torch.Tensor:
    """Differentiable large-memory retrieval (`softmax(Q K^T / sqrt(D)) V`) with live unbiased cold-slot gradients.

    Accepts either:
      - Unheaded: `queries [..., D]`, `keys [M, D]`, `values [M, D]`
      - Multi-head: `queries [B, H, T, D]`, `keys [H, M, D]` (or `[B, H, M, D]`), `values [H, M, D]` (or `[B, H, M, D]`)
    """
    if keys.ndim == 2:
        orig_shape = queries.shape[:-1]
        D = queries.shape[-1]
        q4 = queries.reshape(1, 1, -1, D)
        k4 = keys.unsqueeze(0).unsqueeze(0)
        v4 = values.unsqueeze(0).unsqueeze(0)
        out = attention(
            q4, k4, v4,
            is_causal=False,
            sm_scale=sm_scale,
            mode=mode,
            alpha=alpha,
            pi_min=pi_min,
            tau=tau,
            m_cold=m_cold,
            use_ht_fwd=use_ht_fwd,
            seed=seed,
        )
        return out.reshape(*orig_shape, D)
    elif keys.ndim == 3:
        B, H, T, D = queries.shape
        # Fold batch into query tokens so shared `[H, M, D]` memory is read once without duplicating!
        q4 = queries.transpose(0, 1).reshape(1, H, B * T, D)
        k4 = keys.unsqueeze(0)
        v4 = values.unsqueeze(0)
        out = attention(
            q4, k4, v4,
            is_causal=False,
            sm_scale=sm_scale,
            mode=mode,
            alpha=alpha,
            pi_min=pi_min,
            tau=tau,
            m_cold=m_cold,
            use_ht_fwd=use_ht_fwd,
            seed=seed,
        )
        return out.view(H, B, T, D).transpose(0, 1).contiguous()
    elif keys.ndim == 4:
        return attention(
            queries, keys, values,
            is_causal=False,
            sm_scale=sm_scale,
            mode=mode,
            alpha=alpha,
            pi_min=pi_min,
            tau=tau,
            m_cold=m_cold,
            use_ht_fwd=use_ht_fwd,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported keys.ndim={keys.ndim}; expected 2, 3, or 4.")
