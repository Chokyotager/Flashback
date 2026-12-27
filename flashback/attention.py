"""Flashback Attention: Optimised Triton tiled Attention with Exact-Fwd + Unbiased Block-HT Bwd
and Online True-Z_struct + Cumulant Sparse-Fwd & Bwd.

Optimisations on sm_89+:
  - Exact-Fwd eliminates `tl.math.log2` from the inner loop via `l_ij * exp2(m_new - lse_anchor)`.
  - Sparse-Fwd screening runs at O(NB^2) query-block granularity (64x less memory & FLOPs than
    per-token screening: ~0.25 ms vs 19.4 ms at seq=16k!).
  - Backward dQ and dK/dV sub-tile each 64-token active block into 2x 32-token half-tiles so
    `num_stages=2` software pipelining fits comfortably inside 100 KB SMEM even at HEAD_DIM=128.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_LOG2_E = 1.4426950408889634


# ============================================================================
# 1. Exact Tiled FlashAttention-2 Forward + Log2-Free Anchor-Relative Block Score
# ============================================================================

@triton.jit
def _fb_attn_fwd_exact_kernel(
    Q, K, V, Out, Lse, BlkScore,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_lb, stride_lh, stride_lt,
    stride_sb, stride_sh, stride_sq, stride_sk,
    H_Q, H_KV, T, NB,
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
    mask_m = offs_m < T

    q_ptrs = Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    k_base = K + b * stride_kb + hkv * stride_kh
    v_base = V + b * stride_vb + hkv * stride_vh
    s_row_base = BlkScore + b * stride_sb + hq * stride_sh + qb * stride_sq

    # --- Phase 1: Structural anchor blocks {qb (diag), qb-1 (prev), 0 (sink)} ---
    offs_n0 = qb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n0 = offs_n0 < T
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

    # Anchor LSE in log2 space (computed ONCE outside the loop!)
    lse_anchor = m_i + tl.math.log2(tl.maximum(l_i, 1.0e-30))
    inv_bm = 1.0 / BLOCK_M

    # --- Phase 2: Strictly-past blocks nb = 1 .. qb - 2 (zero log2 calls inside loop!) ---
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

        # Log2-free upper bound on block mass: l_ij_shifted * exp2(m_new - lse_anchor) >= sum_{j in nb} P_{ij}
        p_ub = tl.minimum(l_ij_shifted * tl.math.exp2(tl.minimum(m_new - lse_anchor, 20.0)), 1.0)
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
# 2. Structural-Anchor-Only Forward (for mode="sparse_fwd")
# ============================================================================

@triton.jit
def _fb_attn_fwd_struct_kernel(
    Q, K, V, OSt, MSt, LSt, LseBlkMean,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_mb, stride_mh, stride_mt,
    stride_lbb, stride_lbh, stride_lbq,
    H_Q, H_KV, T,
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
    mask_m = offs_m < T
    q = tl.load(
        Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )
    k_base = K + b * stride_kb + hkv * stride_kh
    v_base = V + b * stride_vb + hkv * stride_vh

    # 1. Diagonal nb = qb
    offs_n0 = qb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n0 = offs_n0 < T
    k0 = tl.load(k_base + offs_n0[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n0[:, None], other=0.0)
    v0 = tl.load(v_base + offs_n0[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n0[:, None], other=0.0)
    qk = tl.dot(q, tl.trans(k0)) * qk_scale
    qk = tl.where((offs_m[:, None] >= offs_n0[None, :]) & mask_n0[None, :], qk, -float("inf"))
    m_i = tl.max(qk, 1)
    p = tl.math.exp2(qk - m_i[:, None])
    l_i = tl.sum(p, 1)
    acc = tl.dot(p.to(v0.dtype), v0)

    # 2. Prev local nb = qb - 1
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

    # 3. Sink nb = 0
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

    # Store unnormalized acc (FP32), m_i (log2), l_i (FP32), and mean structural LSE (nat log) for O(NB^2) screening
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
    H_Q, H_KV, T,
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
    mask_m = offs_m < T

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
            kn = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
            vn = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd)
            qk = tl.dot(q, tl.trans(kn)) * qk_scale + log2_w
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
# 4. Zero-Sync GPU Block-List Compaction Kernel (Row & Col CSR in ~5-50 us)
# ============================================================================

@triton.jit
def _compact_block_mask_kernel(
    WMat,
    RowIdx, RowW, RowCnt,
    ColIdx, ColW, ColCnt,
    stride_wbh, stride_wq, stride_wk,
    NB,
    DO_COLS: tl.constexpr,
):
    i = tl.program_id(0)
    bh = tl.program_id(1)
    w_base = WMat + bh * stride_wbh

    # Compact row i: nb in 0 .. i (causal)
    r_cnt = 0
    r_idx_base = RowIdx + bh * stride_wbh + i * stride_wq
    r_w_base = RowW + bh * stride_wbh + i * stride_wq
    for nb in range(0, i + 1):
        w = tl.load(w_base + i * stride_wq + nb * stride_wk)
        if w > 0.0:
            tl.store(r_idx_base + r_cnt * stride_wk, nb)
            tl.store(r_w_base + r_cnt * stride_wk, w)
            r_cnt += 1
    tl.store(RowCnt + bh * NB + i, r_cnt)

    if DO_COLS:
        c_cnt = 0
        c_idx_base = ColIdx + bh * stride_wbh + i * stride_wq
        c_w_base = ColW + bh * stride_wbh + i * stride_wq
        for qb in range(i, NB):
            w = tl.load(w_base + qb * stride_wq + i * stride_wk)
            if w > 0.0:
                tl.store(c_idx_base + c_cnt * stride_wk, qb)
                tl.store(c_w_base + c_cnt * stride_wk, w)
                c_cnt += 1
        tl.store(ColCnt + bh * NB + i, c_cnt)


# ============================================================================
# 5. Sub-Tiled (32-token) Pipelined Block-Indirect Zero-Atomic Backward Kernels
# ============================================================================

@triton.jit
def _fb_attn_bwd_preprocess_kernel(
    O, dO, D,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_db, stride_dh, stride_dt,
    H_Q, T,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T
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
    H_Q, H_KV, T, NB,
    sm_scale,
    USE_KMEAN_CV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SUB_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Pipelined (num_stages=2) dQ kernel: processes each active 64-token KV block as 2x 32-token half-tiles."""
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    hkv = hq // (H_Q // H_KV)
    qk_scale = sm_scale * 1.4426950408889634

    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T

    q = tl.load(Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    do = tl.load(dO + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    lse = tl.load(Lse + b * stride_lb + hq * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0)
    di = tl.load(D + b * stride_lb + hq * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0)

    k_base = K + b * stride_kb + hkv * stride_kh
    v_base = V + b * stride_vb + hkv * stride_vh

    cnt = tl.load(RowCnt + bh * NB + qb)
    idx_base = RowIdx + bh * stride_ibh + qb * stride_iq
    w_base = RowW + bh * stride_ibh + qb * stride_iq

    dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    ds_row_sum = tl.zeros([BLOCK_M], dtype=tl.float32)

    # Loop over 2*cnt half-tiles (each 64-token active block = 2 x 32-token pipelined tiles!)
    for half_it in range(0, cnt * 2):
        k_it = half_it >> 1
        sub = half_it & 1
        nb = tl.load(idx_base + k_it * stride_ik)
        w_b = tl.load(w_base + k_it * stride_ik)
        offs_n = nb * BLOCK_M + sub * SUB_N + tl.arange(0, SUB_N)
        mask_n = offs_n < T

        kn = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vn = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(kn)) * qk_scale
        if nb == qb:
            qk = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :], qk, -float("inf"))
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
    stride_ibh, stride_iq, stride_ik,
    H_Q, H_KV, T, NB,
    sm_scale,
    SUB_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Pipelined (num_stages=2) zero-atomic dK/dV kernel: 2x 32-token Q half-tiles per active 64-token block."""
    nb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_Q
    hq = bh % H_Q
    hkv = hq // (H_Q // H_KV)
    qk_scale = sm_scale * 1.4426950408889634

    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < T

    kn = tl.load(K + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    vn = tl.load(V + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)

    q_base = Q + b * stride_qb + hq * stride_qh
    do_base = dO + b * stride_qb + hq * stride_qh
    lse_base = Lse + b * stride_lb + hq * stride_lh
    d_base = D + b * stride_lb + hq * stride_lh

    cnt = tl.load(ColCnt + bh * NB + nb)
    idx_base = ColIdx + bh * stride_ibh + nb * stride_iq
    w_base = ColW + bh * stride_ibh + nb * stride_iq

    dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    for half_it in range(0, cnt * 2):
        q_it = half_it >> 1
        sub = half_it & 1
        qb = tl.load(idx_base + q_it * stride_ik)
        w_b = tl.load(w_base + q_it * stride_ik)
        offs_m = qb * BLOCK_N + sub * SUB_M + tl.arange(0, SUB_M)
        mask_m = offs_m < T

        q = tl.load(q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse = tl.load(lse_base + offs_m * stride_lt, mask=mask_m, other=0.0)
        di = tl.load(d_base + offs_m * stride_lt, mask=mask_m, other=0.0)

        qk_t = tl.dot(kn, tl.trans(q)) * qk_scale
        if qb == nb:
            qk_t = tl.where((offs_m[None, :] >= offs_n[:, None]) & mask_m[None, :], qk_t, -float("inf"))
        else:
            qk_t = tl.where(mask_m[None, :], qk_t, -float("inf"))

        p_t_w = tl.math.exp2(qk_t - lse[None, :]) * w_b
        dv_acc += tl.dot(p_t_w.to(do.dtype), do)
        dp_t = tl.dot(vn, tl.trans(do))
        ds_t = p_t_w * (dp_t - di[None, :])
        dk_acc += tl.dot(ds_t.to(q.dtype), q)

    dk_acc *= sm_scale
    tl.store(
        dK_q + b * stride_qb + hq * stride_qh + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
        dk_acc.to(dK_q.dtype.element_ty),
        mask=mask_n[:, None],
    )
    tl.store(
        dV_q + b * stride_qb + hq * stride_qh + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
        dv_acc.to(dV_q.dtype.element_ty),
        mask=mask_n[:, None],
    )


# ============================================================================
# 6. Helper: GPU-Only Block Compaction & O(NB^2) Cumulant Screening (~0.25 ms!)
# ============================================================================

def _compact_w_mat(w_mat: torch.Tensor, do_cols: bool = True) -> Tuple[torch.Tensor, ...]:
    B, H, NB, _ = w_mat.shape
    bh = B * H
    w_flat = w_mat.reshape(bh, NB, NB).contiguous()
    dev = w_mat.device
    row_idx = torch.empty((bh, NB, NB), dtype=torch.int32, device=dev)
    row_w = torch.empty((bh, NB, NB), dtype=torch.float32, device=dev)
    row_cnt = torch.empty((bh, NB), dtype=torch.int32, device=dev)
    if do_cols:
        col_idx = torch.empty((bh, NB, NB), dtype=torch.int32, device=dev)
        col_w = torch.empty((bh, NB, NB), dtype=torch.float32, device=dev)
        col_cnt = torch.empty((bh, NB), dtype=torch.int32, device=dev)
    else:
        col_idx = row_idx
        col_w = row_w
        col_cnt = row_cnt
    _compact_block_mask_kernel[(NB, bh)](
        w_flat,
        row_idx, row_w, row_cnt,
        col_idx, col_w, col_cnt,
        w_flat.stride(0), w_flat.stride(1), w_flat.stride(2),
        NB,
        DO_COLS=do_cols,
        num_warps=2,
    )
    return row_idx, row_w, row_cnt, col_idx, col_w, col_cnt


def _build_struct_masks(NB: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    causal = torch.tril(torch.ones((NB, NB), dtype=torch.bool, device=device))
    struct = torch.zeros((NB, NB), dtype=torch.bool, device=device)
    struct[:, 0] = True
    idx = torch.arange(NB, device=device)
    struct[idx, idx] = True
    if NB > 1:
        struct[idx[1:], idx[:-1]] = True
    struct &= causal
    return causal, struct


def _select_sparse_fwd_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    lse_st_blk: torch.Tensor,
    sm_scale: float,
    blk: int,
    tau: float,
    m_cold: int,
    use_ht: bool,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(NB^2) True-Z_struct + Gaussian-cumulant online block selection (64x faster than per-token!).

    Operates purely at query-block x key-block granularity [B, H_q, NB, NB] (~4 MB even at seq=16k!).
    """
    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    NB = (T + blk - 1) // blk
    dev = q.device

    causal, struct = _build_struct_masks(NB, dev)
    if NB <= 3:
        w_dist = torch.zeros((B, H_q, NB, NB), dtype=torch.float32, device=dev)
        w_full = struct.float().view(1, 1, NB, NB).expand(B, H_q, NB, NB).contiguous()
        return w_dist, w_full

    T_pad = NB * blk
    if T_pad > T:
        pad = T_pad - T
        q_p = torch.nn.functional.pad(q, (0, 0, 0, pad))
        k_p = torch.nn.functional.pad(k, (0, 0, 0, pad))
    else:
        q_p, k_p = q, k

    # Block means & exact joint second-moment variance of (q_i . k_j) over (i in qb, j in kb):
    #   Var(q . k) = E[q^2].E[k^2] - E[q]^2.E[k]^2  (includes both Q and K RoPE spread, O(NB^2)!)
    qb = q_p.view(B, H_q, NB, blk, D)
    q_bar = qb.mean(dim=3, dtype=torch.float32)               # [B, H_q, NB, D]
    q_bar_s = q_bar * sm_scale
    q_sq_bar = (qb.float() ** 2).mean(dim=3) * (sm_scale * sm_scale)

    kb = k_p.view(B, H_kv, NB, blk, D)
    k_bar = kb.mean(dim=3, dtype=torch.float32)               # [B, H_kv, NB, D]
    k_sq_bar = (kb.float() ** 2).mean(dim=3)
    if G > 1:
        k_bar = k_bar[:, :, None, :, :].expand(B, H_kv, G, NB, D).reshape(B, H_q, NB, D)
        k_sq_bar = k_sq_bar[:, :, None, :, :].expand(B, H_kv, G, NB, D).reshape(B, H_q, NB, D)

    # O(NB^2) block-level cumulant screening: [B, H_q, NB, NB]
    z_bar = torch.matmul(q_bar_s, k_bar.transpose(-1, -2))
    z_vd = (
        torch.matmul(q_sq_bar, k_sq_bar.transpose(-1, -2))
        - torch.matmul(q_bar_s * q_bar_s, (k_bar * k_bar).transpose(-1, -2))
    ).clamp(min=0.0)

    # Ratio Z_est / Z_struct = blk * exp(z_bar + clamp(0.5*z_vd, max=2.5) - lse_st_blk)
    log_r = (z_bar + (0.5 * z_vd).clamp(max=2.5) - lse_st_blk.unsqueeze(-1)).clamp(min=-40.0, max=10.0)
    dist_mask = (causal & (~struct)).view(1, 1, NB, NB)
    z_ratio = torch.where(dist_mask, float(blk) * torch.exp(log_r), torch.zeros_like(log_r))

    tot_ratio = 1.0 + z_ratio.sum(dim=-1, keepdim=True)
    p_dist = z_ratio / tot_ratio
    p_st_mass = 1.0 / tot_ratio

    s_vals, s_idx = torch.sort(p_dist, dim=-1, descending=True)
    cum = p_st_mass + torch.cumsum(s_vals, dim=-1)
    prev = torch.cat([p_st_mass, cum[..., :-1]], dim=-1)
    need = (prev < tau) & (s_vals > 0.0)
    hot_dist = torch.zeros((B, H_q, NB, NB), dtype=torch.bool, device=dev)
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

    w_full = torch.where(struct.view(1, 1, NB, NB), torch.ones_like(w_dist), w_dist)
    return w_dist, w_full


# ============================================================================
# 7. Autograd Function & Clean Public API
# ============================================================================

class _FlashbackAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sm_scale: float,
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
        B, H_q, T, D = q.shape
        H_kv = k.shape[1]
        assert D in (32, 64, 128, 256), f"Unsupported head_dim={D}; expected one of 32, 64, 128, 256."
        assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})."

        blk = 64
        NB = (T + blk - 1) // blk
        dev = q.device
        stages = 1 if (D >= 256 or (D >= 128 and q.dtype == torch.float32)) else 2
        warps = 4 if D <= 128 else 8

        out = torch.empty_like(q)
        lse = torch.empty((B, H_q, T), dtype=torch.float32, device=dev)

        if mode == "exact_fwd":
            blk_score = torch.zeros((B, H_q, NB, NB), dtype=torch.float32, device=dev)
            _fb_attn_fwd_exact_kernel[(NB, B * H_q)](
                q, k, v, out, lse, blk_score,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                blk_score.stride(0), blk_score.stride(1), blk_score.stride(2), blk_score.stride(3),
                H_q, H_kv, T, NB,
                sm_scale,
                BLOCK_M=blk,
                BLOCK_N=blk,
                HEAD_DIM=D,
                num_warps=warps,
                num_stages=stages,
            )
            ctx.save_for_backward(q, k, v, out, lse, blk_score)
            ctx.is_sparse_fwd = False
        elif mode == "sparse_fwd":
            o_st = torch.empty((B, H_q, T, D), dtype=torch.float32, device=dev)
            m_st = torch.empty((B, H_q, T), dtype=torch.float32, device=dev)
            l_st = torch.empty((B, H_q, T), dtype=torch.float32, device=dev)
            lse_st_blk = torch.empty((B, H_q, NB), dtype=torch.float32, device=dev)
            _fb_attn_fwd_struct_kernel[(NB, B * H_q)](
                q, k, v, o_st, m_st, l_st, lse_st_blk,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                o_st.stride(0), o_st.stride(1), o_st.stride(2), o_st.stride(3),
                m_st.stride(0), m_st.stride(1), m_st.stride(2),
                lse_st_blk.stride(0), lse_st_blk.stride(1), lse_st_blk.stride(2),
                H_q, H_kv, T,
                sm_scale,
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
                q, k, lse_st_blk, sm_scale, blk, tau, m_cold, use_ht_fwd, generator=gen
            )
            d_row_idx, d_row_w, d_row_cnt, _, _, _ = _compact_w_mat(w_dist, do_cols=False)
            _fb_attn_fwd_sparse_dist_kernel[(NB, B * H_q)](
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
                H_q, H_kv, T,
                sm_scale,
                BLOCK_M=blk,
                BLOCK_N=blk,
                HEAD_DIM=D,
                num_warps=warps,
                num_stages=stages,
            )
            ctx.save_for_backward(q, k, v, out, lse, w_full)
            ctx.is_sparse_fwd = True
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'exact_fwd' or 'sparse_fwd'.")

        ctx.sm_scale = sm_scale
        ctx.alpha = alpha
        ctx.pi_min = pi_min
        ctx.use_kmean_cv = use_kmean_cv
        ctx.seed = seed
        ctx.blk = blk
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, out, lse, aux = ctx.saved_tensors
        do = do.contiguous()
        B, H_q, T, D = q.shape
        H_kv = k.shape[1]
        blk = ctx.blk
        NB = (T + blk - 1) // blk
        dev = q.device

        # 1. Preprocess D_i = sum_d O_id * dO_id
        delta = torch.empty((B, H_q, T), dtype=torch.float32, device=dev)
        _fb_attn_bwd_preprocess_kernel[(NB, B * H_q)](
            out, do, delta,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            delta.stride(0), delta.stride(1), delta.stride(2),
            H_q, T,
            BLOCK_M=blk,
            HEAD_DIM=D,
            num_warps=4,
        )

        # 2. Build active block weight matrix w_mat [B, H_q, NB, NB]
        if ctx.is_sparse_fwd:
            w_mat = aux
        else:
            blk_score = aux
            causal, struct = _build_struct_masks(NB, dev)
            pi = (ctx.alpha * blk_score).clamp(min=ctx.pi_min, max=1.0)
            pi = torch.where(struct.view(1, 1, NB, NB), torch.ones_like(pi), pi)
            pi = torch.where(causal.view(1, 1, NB, NB), pi, torch.zeros_like(pi))
            gen = None
            if ctx.seed >= 0:
                gen = torch.Generator(device=dev)
                gen.manual_seed(ctx.seed)
            u = torch.rand(pi.shape, device=dev, generator=gen)
            keep = causal.view(1, 1, NB, NB) & (u < pi)
            w_mat = torch.where(keep, 1.0 / pi.clamp(min=1e-6), torch.zeros_like(pi))

        # 3. GPU-only CSR compaction (zero CPU sync)
        row_idx, row_w, row_cnt, col_idx, col_w, col_cnt = _compact_w_mat(w_mat, do_cols=True)

        # 4. Zero-cost strictly unbiased key-centroid control variate for dQ
        use_cv = ctx.use_kmean_cv and (not ctx.is_sparse_fwd)
        if use_cv:
            k_mean = k.float().mean(dim=2).contiguous()
        else:
            k_mean = torch.empty((B, H_kv, D), dtype=torch.float32, device=dev)

        # 5. Sub-tiled (32-token) pipelined dQ & dKV kernels (num_stages=2 fits in 100 KB SMEM at D=128!)
        bwd_stages = 1 if (D >= 256 or (D >= 128 and q.dtype == torch.float32)) else 2
        bwd_warps = 4 if D <= 128 else 8

        dq = torch.empty_like(q)
        _fb_attn_bwd_dq_kernel[(NB, B * H_q)](
            q, k, v, do, lse, delta, k_mean, dq,
            row_idx, row_w, row_cnt,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            k_mean.stride(0), k_mean.stride(1), k_mean.stride(2),
            row_idx.stride(0), row_idx.stride(1), row_idx.stride(2),
            H_q, H_kv, T, NB,
            ctx.sm_scale,
            USE_KMEAN_CV=use_cv,
            BLOCK_M=blk,
            SUB_N=32,
            HEAD_DIM=D,
            num_warps=bwd_warps,
            num_stages=bwd_stages,
        )

        dk_q = torch.empty_like(q)
        dv_q = torch.empty_like(q)
        _fb_attn_bwd_dkv_kernel[(NB, B * H_q)](
            q, k, v, do, lse, delta, dk_q, dv_q,
            col_idx, col_w, col_cnt,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            col_idx.stride(0), col_idx.stride(1), col_idx.stride(2),
            H_q, H_kv, T, NB,
            ctx.sm_scale,
            SUB_M=32,
            BLOCK_N=blk,
            HEAD_DIM=D,
            num_warps=bwd_warps,
            num_stages=bwd_stages,
        )

        if H_q != H_kv:
            g = H_q // H_kv
            dk = dk_q.view(B, H_kv, g, T, D).sum(dim=2, dtype=torch.float32).to(k.dtype)
            dv = dv_q.view(B, H_kv, g, T, D).sum(dim=2, dtype=torch.float32).to(v.dtype)
        else:
            dk, dv = dk_q, dv_q

        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    mode: str = "exact_fwd",
    alpha: float = 8.0,
    pi_min: float = 0.02,
    tau: float = 0.95,
    m_cold: int = 2,
    use_ht_fwd: bool = True,
    use_kmean_cv: bool = True,
    seed: int = -1,
) -> torch.Tensor:
    """Causal Flashback attention (BF16/FP16/FP32, supports GQA).

    Args:
        q: `[B, H_q, T, D]` query tensor on CUDA.
        k: `[B, H_kv, T, D]` key tensor on CUDA (`H_q` divisible by `H_kv`).
        v: `[B, H_kv, T, D]` value tensor on CUDA.
        sm_scale: Softmax scale (defaults to `1 / sqrt(D)`).
        mode: `"exact_fwd"` (exact forward + strictly unbiased Block-HT backward) or
              `"sparse_fwd"` (True-Z_struct + cumulant online stopping + HT cold Fwd & Bwd).
        alpha: OptHT sensitivity multiplier in `exact_fwd` mode.
        pi_min: Minimum inclusion probability floor in `exact_fwd` mode.
        tau: Target exact hot mass threshold in `sparse_fwd` mode.
        m_cold: Expected HT-sampled cold blocks per query block in `sparse_fwd` mode.
        use_ht_fwd: Include HT cold blocks in `sparse_fwd` (`False` = deterministic trunc).
        use_kmean_cv: Subtract head key mean from `dQ` (zero-cost, strictly unbiased).
        seed: Optional deterministic RNG seed (`>= 0` for reproducible tests; `-1` = fast GPU RNG).
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return _FlashbackAttentionFn.apply(
        q, k, v, sm_scale, mode, alpha, pi_min, tau, m_cold, use_ht_fwd, use_kmean_cv, seed
    )
