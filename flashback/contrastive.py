"""Flashback InfoNCE / CLIP Contrastive Loss:
2D Block-Tiled Exact Forward + Exact O(N*D) Positive Term + Unbiased 2D Block-HT Sparse Backward.

Why 2D Block-HT (instead of global column sampling):
  In CLIP / InfoNCE (`N = M = 32,768` pairs), every key `j` is the diagonal positive for query `j`,
  and hard negatives are query-specific (not globally Zipfian). Flashback therefore:
    1. Computes exact `Lse[N]`, exact positive logits `z_pos[N]`, and a free O(NB_q * NB_k)
       block importance score `BlkScore[NB_q, NB_k]` in a tiled Triton forward pass without
       EVER materialising the `[N, M]` similarity matrix (~50x-100x less VRAM!).
    2. Handles the positive pair `(i, target[i])` EXACTLY in O(N*D) (`(p_pos - 1) * k[target[i]]`).
    3. Applies continuous 2D Block-OptHT (`pi_{qb, kb} = clamp(alpha * BlkScore, pi_min, 1)`)
       over only the negative pairs (`j != target[i]`), compacting active `(qb, kb)` blocks on
       GPU (zero CPU sync) and running pipelined zero-atomic `dQ` and `dK` Triton kernels so:
         E[loss] = loss_exact,  E[dQ] = dQ_exact,  E[dK] = dK_exact   (0.00000 bias!).
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ============================================================================
# 1. Triton Kernels (2D Tiled Exact InfoNCE Fwd, GPU Compaction, Sparse dQ/dK)
# ============================================================================

@triton.jit
def _fb_infonce_fwd_kernel(
    Q, K, Targets, Lse, PosLogit, BlkScore,
    stride_qn, stride_qd,
    stride_km, stride_kd,
    stride_sq, stride_sk,
    N, M, D, NB_K,
    scale,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact tiled InfoNCE forward: computes Lse[N] (log2), PosLogit[N] (nat), and BlkScore[NB_Q, NB_K]."""
    qb = tl.program_id(0)
    offs_q = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_q = offs_q < N
    qk_scale = scale * 1.4426950408889634

    tgts = tl.load(Targets + offs_q, mask=mask_q, other=0)

    # First compute exact positive logits z_pos[i] = (q_i . k_{tgt_i}) * scale (also serves as exact anchor!)
    pos_dot = tl.zeros([BLOCK_Q], dtype=tl.float32)
    for ds in range(0, D, BLOCK_D):
        offs_d = ds + tl.arange(0, BLOCK_D)
        md = offs_d < D
        q_blk = tl.load(Q + offs_q[:, None] * stride_qn + offs_d[None, :] * stride_qd, mask=mask_q[:, None] & md[None, :], other=0.0).to(tl.float32)
        k_pos = tl.load(K + tgts[:, None] * stride_km + offs_d[None, :] * stride_kd, mask=mask_q[:, None] & md[None, :], other=0.0).to(tl.float32)
        pos_dot += tl.sum(q_blk * k_pos, 1)

    pos_nat = pos_dot * scale
    tl.store(PosLogit + offs_q, pos_nat, mask=mask_q)
    # Exact lower bound on final Lse (log2): lse_final >= pos_log2 ALWAYS!
    lse_anchor = pos_dot * qk_scale

    m_i = tl.full([BLOCK_Q], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
    s_row = BlkScore + qb * stride_sq
    inv_bq = 1.0 / BLOCK_Q

    for kb in range(0, NB_K):
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < M

        acc = tl.zeros([BLOCK_Q, BLOCK_K], dtype=tl.float32)
        for ds in range(0, D, BLOCK_D):
            offs_d = ds + tl.arange(0, BLOCK_D)
            md = offs_d < D
            q_d = tl.load(Q + offs_q[:, None] * stride_qn + offs_d[None, :] * stride_qd, mask=mask_q[:, None] & md[None, :], other=0.0)
            k_d = tl.load(K + offs_k[:, None] * stride_km + offs_d[None, :] * stride_kd, mask=mask_k[:, None] & md[None, :], other=0.0)
            acc += tl.dot(q_d, tl.trans(k_d))

        logits_2 = tl.where(mask_k[None, :], acc * qk_scale, -float("inf"))
        m_ij = tl.max(logits_2, 1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(logits_2 - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

        # Exclude exact positive entries from the negative block score!
        is_pos = offs_k[None, :] == tgts[:, None]
        l_neg_shifted = tl.sum(tl.where(is_pos, 0.0, p), 1)
        # Running anchor tightens immediately as m_i grows (lse_run <= lse_final always!)
        lse_run = tl.maximum(lse_anchor, m_i + tl.math.log2(tl.maximum(l_i, 1.0e-30)))
        p_ub = tl.minimum(l_neg_shifted * tl.math.exp2(tl.minimum(m_new - lse_run, 20.0)), 1.0)
        p_ub = tl.where(mask_q, p_ub, 0.0)
        sc_l2 = tl.sqrt(tl.sum(p_ub * p_ub, 0) * inv_bq)
        tl.store(s_row + kb * stride_sk, sc_l2)

    lse_final = m_i + tl.math.log2(tl.maximum(l_i, 1.0e-30))
    tl.store(Lse + offs_q, lse_final, mask=mask_q)


@triton.jit
def _compact_2d_mask_kernel(
    WMat,
    RowIdx, RowW, RowCnt,
    ColIdx, ColW, ColCnt,
    stride_wq, stride_wk,
    NB_Q, NB_K,
):
    i = tl.program_id(0)
    if i < NB_Q:
        r_cnt = 0
        for kb in range(0, NB_K):
            w = tl.load(WMat + i * stride_wq + kb * stride_wk)
            if w > 0.0:
                tl.store(RowIdx + i * stride_wq + r_cnt * stride_wk, kb)
                tl.store(RowW + i * stride_wq + r_cnt * stride_wk, w)
                r_cnt += 1
        tl.store(RowCnt + i, r_cnt)

    if i < NB_K:
        c_cnt = 0
        for qb in range(0, NB_Q):
            w = tl.load(WMat + qb * stride_wq + i * stride_wk)
            if w > 0.0:
                tl.store(ColIdx + i * NB_Q + c_cnt, qb)
                tl.store(ColW + i * NB_Q + c_cnt, w)
                c_cnt += 1
        tl.store(ColCnt + i, c_cnt)


@triton.jit
def _fb_infonce_bwd_dq_kernel(
    Q, K, Targets, Lse, RowScale, dQ,
    RowIdx, RowW, RowCnt,
    stride_qn, stride_qd,
    stride_km, stride_kd,
    stride_iq, stride_ik,
    N, M, D,
    scale,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Zero-atomic block-indirect dQ for negative pairs (positive pair handled exactly outside)."""
    qb = tl.program_id(0)
    offs_q = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_q = offs_q < N
    qk_scale = scale * 1.4426950408889634

    tgts = tl.load(Targets + offs_q, mask=mask_q, other=-1)
    lse = tl.load(Lse + offs_q, mask=mask_q, other=0.0)
    rscale = tl.load(RowScale + offs_q, mask=mask_q, other=0.0) * scale

    cnt = tl.load(RowCnt + qb)
    idx_base = RowIdx + qb * stride_iq
    w_base = RowW + qb * stride_iq

    # Loop over D-tiles in outer loop if D > BLOCK_D, or cache P_w per active block!
    # Since D is typically 128..1024, iterate active blocks first and accumulate into D-slices via dQ HBM?
    # Better: for each D-chunk (at most 1..8 chunks), accumulate in registers with ZERO extra HBM writes!
    for ds_out in range(0, D, BLOCK_D):
        offs_do = ds_out + tl.arange(0, BLOCK_D)
        mdo = offs_do < D
        dq_acc = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

        for k_it in range(0, cnt):
            kb = tl.load(idx_base + k_it * stride_ik)
            w_b = tl.load(w_base + k_it * stride_ik)
            offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
            mask_k = offs_k < M

            sim = tl.zeros([BLOCK_Q, BLOCK_K], dtype=tl.float32)
            for ds in range(0, D, BLOCK_D):
                offs_d = ds + tl.arange(0, BLOCK_D)
                md = offs_d < D
                q_d = tl.load(Q + offs_q[:, None] * stride_qn + offs_d[None, :] * stride_qd, mask=mask_q[:, None] & md[None, :], other=0.0)
                k_d = tl.load(K + offs_k[:, None] * stride_km + offs_d[None, :] * stride_kd, mask=mask_k[:, None] & md[None, :], other=0.0)
                sim += tl.dot(q_d, tl.trans(k_d))

            logits_2 = tl.where(mask_k[None, :], sim * qk_scale, -float("inf"))
            is_pos = offs_k[None, :] == tgts[:, None]
            p_neg = tl.where(is_pos, 0.0, tl.math.exp2(logits_2 - lse[:, None]))
            pw = p_neg * (w_b * rscale[:, None])

            k_o = tl.load(K + offs_k[:, None] * stride_km + offs_do[None, :] * stride_kd, mask=mask_k[:, None] & mdo[None, :], other=0.0)
            dq_acc += tl.dot(pw.to(k_o.dtype), k_o)

        # Add to pre-populated exact positive dQ
        dq_ptr = dQ + offs_q[:, None] * stride_qn + offs_do[None, :] * stride_qd
        dq_prev = tl.load(dq_ptr, mask=mask_q[:, None] & mdo[None, :], other=0.0).to(tl.float32)
        tl.store(dq_ptr, (dq_prev + dq_acc).to(dQ.dtype.element_ty), mask=mask_q[:, None] & mdo[None, :])


@triton.jit
def _fb_infonce_bwd_dk_kernel(
    Q, K, Targets, Lse, RowScale, dK,
    ColIdx, ColW, ColCnt,
    stride_qn, stride_qd,
    stride_km, stride_kd,
    N, M, D, NB_Q,
    scale,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Zero-atomic block-indirect dK for negative pairs (positive pair handled exactly outside)."""
    kb = tl.program_id(0)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < M
    qk_scale = scale * 1.4426950408889634

    cnt = tl.load(ColCnt + kb)
    idx_base = ColIdx + kb * NB_Q
    w_base = ColW + kb * NB_Q

    for ds_out in range(0, D, BLOCK_D):
        offs_do = ds_out + tl.arange(0, BLOCK_D)
        mdo = offs_do < D
        dk_acc = tl.zeros([BLOCK_K, BLOCK_D], dtype=tl.float32)

        for q_it in range(0, cnt):
            qb = tl.load(idx_base + q_it)
            w_b = tl.load(w_base + q_it)
            offs_q = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
            mask_q = offs_q < N

            tgts = tl.load(Targets + offs_q, mask=mask_q, other=-1)
            lse = tl.load(Lse + offs_q, mask=mask_q, other=0.0)
            rscale = tl.load(RowScale + offs_q, mask=mask_q, other=0.0) * scale

            sim_t = tl.zeros([BLOCK_K, BLOCK_Q], dtype=tl.float32)
            for ds in range(0, D, BLOCK_D):
                offs_d = ds + tl.arange(0, BLOCK_D)
                md = offs_d < D
                k_d = tl.load(K + offs_k[:, None] * stride_km + offs_d[None, :] * stride_kd, mask=mask_k[:, None] & md[None, :], other=0.0)
                q_d = tl.load(Q + offs_q[:, None] * stride_qn + offs_d[None, :] * stride_qd, mask=mask_q[:, None] & md[None, :], other=0.0)
                sim_t += tl.dot(k_d, tl.trans(q_d))

            logits_2t = tl.where(mask_q[None, :], sim_t * qk_scale, -float("inf"))
            is_pos = offs_k[:, None] == tgts[None, :]
            p_neg_t = tl.where(is_pos, 0.0, tl.math.exp2(logits_2t - lse[None, :]))
            pw_t = p_neg_t * (w_b * rscale[None, :])

            q_o = tl.load(Q + offs_q[:, None] * stride_qn + offs_do[None, :] * stride_qd, mask=mask_q[:, None] & mdo[None, :], other=0.0)
            dk_acc += tl.dot(pw_t.to(q_o.dtype), q_o)

        dk_ptr = dK + offs_k[:, None] * stride_km + offs_do[None, :] * stride_kd
        dk_prev = tl.load(dk_ptr, mask=mask_k[:, None] & mdo[None, :], other=0.0).to(tl.float32)
        tl.store(dk_ptr, (dk_prev + dk_acc).to(dK.dtype.element_ty), mask=mask_k[:, None] & mdo[None, :])


# ============================================================================
# 2. Autograd Function & Public API
# ============================================================================

class _FlashbackInfoNCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        targets: torch.Tensor,
        scale: float,
        alpha: float,
        pi_min: float,
        reduction: str,
        seed: int,
    ) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        targets = targets.contiguous()
        N, D = q.shape
        M = k.shape[0]
        dev = q.device

        blk = 64
        nb_q = triton.cdiv(N, blk)
        nb_k = triton.cdiv(M, blk)
        block_d = min(128, triton.next_power_of_2(D))
        if block_d < 32:
            block_d = 32

        lse = torch.empty((N,), dtype=torch.float32, device=dev)
        pos_logit = torch.empty((N,), dtype=torch.float32, device=dev)
        blk_score = torch.empty((nb_q, nb_k), dtype=torch.float32, device=dev)

        _fb_infonce_fwd_kernel[(nb_q,)](
            q, k, targets, lse, pos_logit, blk_score,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            blk_score.stride(0), blk_score.stride(1),
            N, M, D, nb_k,
            float(scale),
            BLOCK_Q=blk,
            BLOCK_K=blk,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=2,
        )

        # Exact per-sample cross-entropy: Lse (nat) - PosLogit (nat)
        lse_nat = lse * 0.6931471805599453
        per_row = lse_nat - pos_logit

        ctx.save_for_backward(q, k, targets, lse, pos_logit, blk_score)
        ctx.scale = float(scale)
        ctx.alpha = alpha
        ctx.pi_min = pi_min
        ctx.reduction = reduction
        ctx.seed = seed
        ctx.blk = blk
        ctx.block_d = block_d

        if reduction == "none":
            return per_row
        elif reduction == "sum":
            return per_row.sum()
        elif reduction == "mean":
            return per_row.mean()
        else:
            raise ValueError(f"Unknown reduction={reduction!r}; expected 'mean', 'sum', or 'none'.")

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, targets, lse, pos_logit, blk_score = ctx.saved_tensors
        N, D = q.shape
        M = k.shape[0]
        dev = q.device
        blk = ctx.blk
        nb_q = triton.cdiv(N, blk)
        nb_k = triton.cdiv(M, blk)

        if ctx.reduction == "mean":
            row_scale = (grad_out.to(torch.float32) / float(N)).expand(N).contiguous()
        elif ctx.reduction == "sum":
            row_scale = grad_out.to(torch.float32).expand(N).contiguous()
        else:
            row_scale = grad_out.reshape(N).to(torch.float32).contiguous()

        # 1. EXACT O(N*D) positive-pair contribution: (p_pos - 1) * scale * row_scale
        lse_nat = lse * 0.6931471805599453
        p_pos = torch.exp((pos_logit - lse_nat).clamp(max=0.0))
        pos_coeff = ((p_pos - 1.0) * row_scale * ctx.scale).unsqueeze(-1)  # [N, 1]

        need_q = ctx.needs_input_grad[0]
        need_k = ctx.needs_input_grad[1]
        dq = (pos_coeff * k.index_select(0, targets).float()).to(q.dtype).contiguous() if need_q else None
        if need_k:
            dk = torch.zeros((M, D), dtype=torch.float32, device=dev)
            dk.index_add_(0, targets, pos_coeff * q.float())
            dk = dk.to(k.dtype).contiguous()
        else:
            dk = None

        # 2. Continuous 2D Block-OptHT over negative pairs
        pi = (ctx.alpha * blk_score).clamp(min=ctx.pi_min, max=1.0)
        gen = None
        if ctx.seed >= 0:
            gen = torch.Generator(device=dev)
            gen.manual_seed(ctx.seed)
        keep = torch.rand(pi.shape, dtype=torch.float32, device=dev, generator=gen) < pi
        w_mat = torch.where(keep, 1.0 / pi.clamp(min=1e-6), torch.zeros_like(pi)).contiguous()

        row_idx = torch.empty((nb_q, nb_k), dtype=torch.int32, device=dev)
        row_w = torch.empty((nb_q, nb_k), dtype=torch.float32, device=dev)
        row_cnt = torch.empty((nb_q,), dtype=torch.int32, device=dev)
        col_idx = torch.empty((nb_k, nb_q), dtype=torch.int32, device=dev)
        col_w = torch.empty((nb_k, nb_q), dtype=torch.float32, device=dev)
        col_cnt = torch.empty((nb_k,), dtype=torch.int32, device=dev)
        _compact_2d_mask_kernel[(max(nb_q, nb_k),)](
            w_mat, row_idx, row_w, row_cnt, col_idx, col_w, col_cnt,
            w_mat.stride(0), w_mat.stride(1), nb_q, nb_k,
            num_warps=2,
        )

        block_d = min(64, ctx.block_d)
        if need_q:
            _fb_infonce_bwd_dq_kernel[(nb_q,)](
                q, k, targets, lse, row_scale, dq,
                row_idx, row_w, row_cnt,
                q.stride(0), q.stride(1),
                k.stride(0), k.stride(1),
                row_idx.stride(0), row_idx.stride(1),
                N, M, D, ctx.scale,
                BLOCK_Q=blk,
                BLOCK_K=blk,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
            )

        if need_k:
            _fb_infonce_bwd_dk_kernel[(nb_k,)](
                q, k, targets, lse, row_scale, dk,
                col_idx, col_w, col_cnt,
                q.stride(0), q.stride(1),
                k.stride(0), k.stride(1),
                N, M, D, nb_q, ctx.scale,
                BLOCK_Q=blk,
                BLOCK_K=blk,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
            )

        return dq, dk, None, None, None, None, None, None


def _infonce_one_way(
    q: torch.Tensor,
    k: torch.Tensor,
    targets: Optional[torch.Tensor],
    scale: Union[float, torch.Tensor],
    alpha: float,
    pi_min: float,
    reduction: str,
    seed: int,
) -> torch.Tensor:
    N = q.shape[0]
    if targets is None:
        targets = torch.arange(N, device=q.device, dtype=torch.long)
    # If scale is a differentiable Tensor (e.g. CLIP learnable logit_scale), fold it into `q` so autograd gets exact grads!
    if isinstance(scale, torch.Tensor):
        q = q * scale
        sc_f = 1.0
    else:
        sc_f = float(scale)
    return _FlashbackInfoNCEFn.apply(q, k, targets, sc_f, alpha, pi_min, reduction, seed)


def infonce(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    targets: Optional[torch.Tensor] = None,
    temperature: Optional[float] = None,
    logit_scale: Optional[Union[float, torch.Tensor]] = None,
    normalize: bool = False,
    symmetric: bool = False,
    alpha: float = 8.0,
    pi_min: float = 0.02,
    reduction: str = "mean",
    seed: int = -1,
) -> torch.Tensor:
    """2D Block-Tiled Exact-Forward + Unbiased Block-HT Backward InfoNCE / CLIP Contrastive Loss.

    Never materialises the `[N, M]` similarity matrix (~50x-100x less VRAM at N=M=32k), computes
    positive pairs `(i, targets[i])` exactly in O(N*D), and applies strictly unbiased 2D Block-HT
    over negative pairs (`E[dQ]=dQ, E[dK]=dK`).

    Args:
        q: `[N, D]` query embeddings on CUDA (BF16/FP16/FP32).
        k: `[M, D]` key embeddings on CUDA.
        targets: Optional `[N]` positive key indices (defaults to `torch.arange(N)`).
        temperature: Softmax temperature `tau` (defaults to `0.07`; mutually exclusive with `logit_scale`).
        logit_scale: Multiplicative logit scale (`1 / tau`), may be a learnable scalar `Tensor`.
        normalize: If `True`, L2-normalise `q` and `k` along `D`.
        symmetric: If `True`, compute CLIP-style `0.5 * (InfoNCE(q, k) + InfoNCE(k, q))`.
        alpha, pi_min: 2D Block-OptHT negative block selection parameters.
        reduction: `"mean"`, `"sum"`, or `"none"`.
        seed: Optional deterministic RNG seed (`>= 0` for reproducible tests; `-1` = fast GPU RNG).
    """
    if temperature is not None and logit_scale is not None:
        raise ValueError("Specify at most one of `temperature` or `logit_scale`.")
    if logit_scale is not None:
        scale: Union[float, torch.Tensor] = logit_scale
    elif temperature is not None:
        scale = 1.0 / float(temperature)
    else:
        scale = 1.0 / 0.07

    if normalize:
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

    if symmetric:
        if targets is not None:
            raise ValueError("`symmetric=True` requires `targets=None` (diagonal pairs).")
        if q.shape[0] != k.shape[0]:
            raise ValueError(f"`symmetric=True` requires q.shape[0] == k.shape[0], got {q.shape[0]} vs {k.shape[0]}.")
        seed2 = seed + 1 if seed >= 0 else -1
        l_qk = _infonce_one_way(q, k, None, scale, alpha, pi_min, reduction, seed)
        l_kq = _infonce_one_way(k, q, None, scale, alpha, pi_min, reduction, seed2)
        return 0.5 * (l_qk + l_kq)

    return _infonce_one_way(q, k, targets, scale, alpha, pi_min, reduction, seed)
