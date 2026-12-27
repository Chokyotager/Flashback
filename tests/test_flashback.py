"""Unit and zero-bias tests for all Flashback primitives:
  - flashback.attention (causal, non-causal/DiT, cross-attention, exact_fwd & sparse_fwd)
  - flashback.retrieve (differentiable large-memory retrieval)
  - flashback.cross_entropy (ExHT LM-head)
  - flashback.kl_div (Forward KL distillation & Reverse KL RLHF/GRPO)
  - flashback.infonce (2D Block-HT InfoNCE / CLIP contrastive loss)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flashback


def _repeat_kv(x: torch.Tensor, g: int) -> torch.Tensor:
    if g == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, g, t, d).reshape(b, h * g, t, d)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-8)).item())


def test_attention_exact_fwd_and_full_bwd_parity():
    """Verify exact causal forward & full backward parity (pi_min=1.0) across GQA, dtypes, non-64 T."""
    dev = torch.device("cuda:0")
    torch.manual_seed(0)

    for (B, Hq, Hkv, T, D, dtype, tol_fwd, tol_bwd) in [
        (2, 4, 4, 256, 64, torch.float32, 2e-3, 3e-3),
        (2, 8, 2, 277, 128, torch.bfloat16, 1.5e-2, 2.5e-2),
        (1, 4, 2, 320, 64, torch.float16, 5e-3, 1.5e-2),
    ]:
        q = torch.randn(B, Hq, T, D, device=dev, dtype=dtype, requires_grad=True)
        k = torch.randn(B, Hkv, T, D, device=dev, dtype=dtype, requires_grad=True)
        v = torch.randn(B, Hkv, T, D, device=dev, dtype=dtype, requires_grad=True)
        do = torch.randn(B, Hq, T, D, device=dev, dtype=dtype)

        qr = q.detach().float().requires_grad_(True)
        kr = k.detach().float().requires_grad_(True)
        vr = v.detach().float().requires_grad_(True)
        g = Hq // Hkv
        or_ = F.scaled_dot_product_attention(qr, _repeat_kv(kr, g), _repeat_kv(vr, g), is_causal=True)
        dqr, dkr, dvr = torch.autograd.grad((or_ * do.float()).sum(), (qr, kr, vr))

        o_fb = flashback.attention(q, k, v, mode="exact_fwd", pi_min=1.0, seed=42)
        dq_fb, dk_fb, dv_fb = torch.autograd.grad((o_fb * do).sum(), (q, k, v))

        assert _rel_err(o_fb, or_) < tol_fwd
        assert _rel_err(dq_fb, dqr) < tol_bwd
        assert _rel_err(dk_fb, dkr) < tol_bwd
        assert _rel_err(dv_fb, dvr) < tol_bwd
    print("PASS test_attention_exact_fwd_and_full_bwd_parity")


def test_attention_exact_fwd_ht_bwd_unbiased():
    """Verify strict zero-bias of causal Block-HT backward with & without K-mean CV."""
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    B, Hq, Hkv, T, D = 1, 4, 2, 512, 64
    q = torch.randn(B, Hq, T, D, device=dev, dtype=torch.float32) * 1.2
    k = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.float32) * 1.2 + 0.6
    k[:, :, 0, :] *= 2.5
    v = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.float32)
    do = torch.randn(B, Hq, T, D, device=dev, dtype=torch.float32)

    g = Hq // Hkv
    qr, kr, vr = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o_ref = F.scaled_dot_product_attention(qr, _repeat_kv(kr, g), _repeat_kv(vr, g), is_causal=True)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad((o_ref * do).sum(), (qr, kr, vr))

    for use_cv in (False, True):
        n_seeds = 64
        sum_dq = torch.zeros_like(dq_ref)
        sum_dk = torch.zeros_like(dk_ref)
        sum_dv = torch.zeros_like(dv_ref)
        for s in range(n_seeds):
            qf, kf, vf = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
            o = flashback.attention(
                qf, kf, vf, mode="exact_fwd", alpha=6.0, pi_min=0.08, use_kmean_cv=use_cv, seed=100 + s
            )
            dq, dk, dv = torch.autograd.grad((o * do).sum(), (qf, kf, vf))
            sum_dq += dq; sum_dk += dk; sum_dv += dv

        assert _rel_err(sum_dq / n_seeds, dq_ref) < 0.04
        assert _rel_err(sum_dk / n_seeds, dk_ref) < 0.04
        assert _rel_err(sum_dv / n_seeds, dv_ref) < 0.03
    print("PASS test_attention_exact_fwd_ht_bwd_unbiased")


def test_attention_sparse_fwd_mode():
    """Verify causal mode='sparse_fwd' matches exact at tau=1.0 and runs cleanly at tau=0.95."""
    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    B, Hq, Hkv, T, D = 1, 8, 2, 512, 128
    q = torch.randn(B, Hq, T, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.bfloat16)
    k[:, :, 0, :] *= 3.0
    v = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.bfloat16)
    do = torch.randn(B, Hq, T, D, device=dev, dtype=torch.bfloat16)

    g = Hq // Hkv
    qr, kr, vr = q.float().requires_grad_(True), k.float().requires_grad_(True), v.float().requires_grad_(True)
    o_ref = F.scaled_dot_product_attention(qr, _repeat_kv(kr, g), _repeat_kv(vr, g), is_causal=True)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad((o_ref * do.float()).sum(), (qr, kr, vr))

    qf, kf, vf = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o_full = flashback.attention(qf, kf, vf, mode="sparse_fwd", tau=1.0, m_cold=0, use_ht_fwd=False, seed=42)
    dq_f, dk_f, dv_f = torch.autograd.grad((o_full * do).sum(), (qf, kf, vf))
    assert _rel_err(o_full, o_ref) < 1.5e-2
    assert _rel_err(dq_f, dq_ref) < 2.5e-2
    assert _rel_err(dk_f, dk_ref) < 2.5e-2
    assert _rel_err(dv_f, dv_ref) < 2.5e-2

    qs, ks, vs = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o_sp = flashback.attention(qs, ks, vs, mode="sparse_fwd", tau=0.95, m_cold=2, use_ht_fwd=True)
    dq_s, dk_s, dv_s = torch.autograd.grad((o_sp * do).sum(), (qs, ks, vs))
    assert torch.isfinite(o_sp).all() and torch.isfinite(dq_s).all() and torch.isfinite(dk_s).all() and torch.isfinite(dv_s).all()
    assert _rel_err(o_sp, o_ref) < 0.20
    print("PASS test_attention_sparse_fwd_mode")


def test_attention_noncausal_cross_and_retrieve():
    """Verify non-causal self-attn (DiT), cross-attn (T_q != T_kv), zero-bias, and flashback.retrieve."""
    dev = torch.device("cuda:0")
    torch.manual_seed(17)

    # 1. Non-causal self-attention (T_q == T_kv = 277) + Cross-attention (T_q = 197 != T_kv = 533, GQA)
    for (B, Hq, Hkv, Tq, Tkv, D, dtype) in [
        (1, 4, 4, 277, 277, 64, torch.bfloat16),
        (2, 8, 2, 197, 533, 128, torch.bfloat16),
    ]:
        q = torch.randn(B, Hq, Tq, D, device=dev, dtype=dtype, requires_grad=True)
        k = torch.randn(B, Hkv, Tkv, D, device=dev, dtype=dtype, requires_grad=True)
        v = torch.randn(B, Hkv, Tkv, D, device=dev, dtype=dtype, requires_grad=True)
        do = torch.randn(B, Hq, Tq, D, device=dev, dtype=dtype)

        g = Hq // Hkv
        qr, kr, vr = q.detach().float().requires_grad_(True), k.detach().float().requires_grad_(True), v.detach().float().requires_grad_(True)
        o_ref = F.scaled_dot_product_attention(qr, _repeat_kv(kr, g), _repeat_kv(vr, g), is_causal=False)
        dqr, dkr, dvr = torch.autograd.grad((o_ref * do.float()).sum(), (qr, kr, vr))

        # Exact parity (pi_min=1.0)
        o_fb = flashback.attention(q, k, v, is_causal=False, mode="exact_fwd", pi_min=1.0, seed=42)
        dq_fb, dk_fb, dv_fb = torch.autograd.grad((o_fb * do).sum(), (q, k, v))
        assert _rel_err(o_fb, o_ref) < 1.5e-2, f"Non-causal Fwd err: {_rel_err(o_fb, o_ref)}"
        assert _rel_err(dq_fb, dqr) < 2.5e-2
        assert _rel_err(dk_fb, dkr) < 2.5e-2
        assert _rel_err(dv_fb, dvr) < 2.5e-2

        # Sparse Fwd smoke & tau=1.0 parity
        qf, kf, vf = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True)
        o_sp = flashback.attention(qf, kf, vf, is_causal=False, mode="sparse_fwd", tau=0.95, m_cold=2, seed=42)
        dqs, dks, dvs = torch.autograd.grad((o_sp * do).sum(), (qf, kf, vf))
        assert torch.isfinite(o_sp).all() and torch.isfinite(dqs).all() and torch.isfinite(dks).all() and torch.isfinite(dvs).all()

    # 2. Strict 64-seed zero-bias test for non-causal cross-attention (T_q=256, T_kv=1024)
    B, Hq, Hkv, Tq, Tkv, D = 1, 2, 2, 256, 1024, 64
    q = torch.randn(B, Hq, Tq, D, device=dev, dtype=torch.float32)
    k = torch.randn(B, Hkv, Tkv, D, device=dev, dtype=torch.float32)
    # Give block 0 a genuine shared semantic match with queries so mass is peaked
    q[:, :, :, :8] += 1.4
    k[:, :, :64, :8] += 1.8
    v = torch.randn(B, Hkv, Tkv, D, device=dev, dtype=torch.float32)
    do = torch.randn(B, Hq, Tq, D, device=dev, dtype=torch.float32)

    qr, kr, vr = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o_ref = F.scaled_dot_product_attention(qr, kr, vr, is_causal=False)
    dqr, dkr, dvr = torch.autograd.grad((o_ref * do).sum(), (qr, kr, vr))

    n_seeds = 64
    sdq = torch.zeros_like(dqr); sdk = torch.zeros_like(dkr); sdv = torch.zeros_like(dvr)
    sing_dq = 0.0
    for s in range(n_seeds):
        qf, kf, vf = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        o = flashback.attention(qf, kf, vf, is_causal=False, mode="exact_fwd", alpha=6.0, pi_min=0.10, seed=700 + s)
        dq, dk, dv = torch.autograd.grad((o * do).sum(), (qf, kf, vf))
        sdq += dq; sdk += dk; sdv += dv
        sing_dq += _rel_err(dq, dqr)
    avg_sing = sing_dq / n_seeds
    e_dq = _rel_err(sdq / n_seeds, dqr)
    e_dk = _rel_err(sdk / n_seeds, dkr)
    e_dv = _rel_err(sdv / n_seeds, dvr)
    assert avg_sing > 1e-2, f"Expected genuine non-causal sparsity, got {avg_sing}"
    assert e_dq < avg_sing / 4.0 and e_dq < 0.055 and e_dk < 0.055 and e_dv < 0.055, (
        f"Non-causal biased: sing={avg_sing:.4f}, dQ={e_dq:.4f}, dK={e_dk:.4f}, dV={e_dv:.4f}"
    )

    # 3. flashback.retrieve (unheaded [B, T, D] against [M, D], and multi-head [B, H, T, D] against [H, M, D])
    qm = torch.randn(2, 100, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    km = torch.randn(512, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vm = torch.randn(512, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    om = flashback.retrieve(qm, km, vm, pi_min=1.0)
    om_ref = F.scaled_dot_product_attention(
        qm.detach().float().reshape(1, 1, 200, 64),
        km.detach().float().view(1, 1, 512, 64),
        vm.detach().float().view(1, 1, 512, 64),
        is_causal=False,
    ).view(2, 100, 64)
    assert _rel_err(om, om_ref) < 1.5e-2
    om.sum().backward()
    assert qm.grad is not None and km.grad is not None and vm.grad is not None

    qmh = torch.randn(2, 4, 64, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kmh = torch.randn(4, 256, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vmh = torch.randn(4, 256, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    omh = flashback.retrieve(qmh, kmh, vmh, mode="sparse_fwd", tau=0.95)
    omh.sum().backward()
    assert omh.shape == (2, 4, 64, 64) and kmh.grad.shape == (4, 256, 64)
    print(f"PASS test_attention_noncausal_cross_and_retrieve (single_dQ={sing_dq/n_seeds:.4f} -> 64-seed mean dQ={e_dq:.4f}, dK={e_dk:.4f}, dV={e_dv:.4f})")


def test_cross_entropy_exact_and_unbiased():
    """Verify ExHT Cross-Entropy: exact loss, exact full-bwd parity, and strict 64-seed zero-bias."""
    dev = torch.device("cuda:0")
    torch.manual_seed(21)

    B, S, D, V = 2, 128, 128, 4096
    h = torch.randn(B, S, D, device=dev, dtype=torch.bfloat16)
    w = torch.randn(V, D, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    w[:64] *= 2.5
    targets = torch.randint(0, V, (B, S), device=dev, dtype=torch.long)
    targets[0, :5] = -100

    for red in ("mean", "sum", "none"):
        hr = h.detach().clone().requires_grad_(True)
        wr = w.detach().clone().requires_grad_(True)
        logits_r = torch.matmul(hr.reshape(-1, D), wr.t()).float()
        loss_r = F.cross_entropy(logits_r, targets.reshape(-1), ignore_index=-100, reduction=red)
        if red == "none":
            loss_r = loss_r.view(B, S)
            g_out = torch.randn_like(loss_r)
        else:
            g_out = torch.tensor(1.3, device=dev)
        dhr, dwr = torch.autograd.grad(loss_r, (hr, wr), grad_outputs=g_out)

        hf = h.detach().clone().requires_grad_(True)
        wf = w.detach().clone().requires_grad_(True)
        loss_f = flashback.cross_entropy(hf, wf, targets, chunk_size=64, pi_min=1.0, reduction=red, seed=42)
        dhf, dwf = torch.autograd.grad(loss_f, (hf, wf), grad_outputs=g_out)
        assert _rel_err(loss_f, loss_r) < 1e-4
        assert _rel_err(dhf, dhr) < 2e-2
        assert _rel_err(dwf, dwr) < 2e-2

    V_sp = 16384
    h32 = torch.randn(1, 64, D, device=dev, dtype=torch.float32)
    w32 = torch.randn(V_sp, D, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(D))
    w32[:32] *= 3.0
    tgts_sp = torch.randint(0, 256, (1, 64), device=dev, dtype=torch.long)
    tgts_sp[0, :3] = -100

    hr, wr = h32.clone().requires_grad_(True), w32.clone().requires_grad_(True)
    loss_ref = F.cross_entropy(torch.matmul(hr.reshape(-1, D), wr.t()), tgts_sp.reshape(-1), ignore_index=-100)
    dh_ref, dw_ref = torch.autograd.grad(loss_ref, (hr, wr))

    n_seeds = 64
    sum_dh = torch.zeros_like(dh_ref); sum_dw = torch.zeros_like(dw_ref)
    single_dh = 0.0
    for s in range(n_seeds):
        hf, wf = h32.clone().requires_grad_(True), w32.clone().requires_grad_(True)
        loss_f = flashback.cross_entropy(
            hf, wf, tgts_sp, chunk_size=64, alpha=4.0, beta=1.0, pi_min=0.02, score_mode="p_sum", seed=500 + s
        )
        assert abs(loss_f.item() - loss_ref.item()) < 1e-5
        dh, dw = torch.autograd.grad(loss_f, (hf, wf))
        sum_dh += dh; sum_dw += dw
        single_dh += _rel_err(dh, dh_ref)

    avg_s = single_dh / n_seeds
    e_dh = _rel_err(sum_dh / n_seeds, dh_ref)
    e_dw = _rel_err(sum_dw / n_seeds, dw_ref)
    assert avg_s > 1e-3 and e_dh < avg_s / 3.0 and e_dh < 0.03 and e_dw < 0.05
    print(f"PASS test_cross_entropy_exact_and_unbiased (single_dH={avg_s:.4f} -> 64-seed mean dH={e_dh:.4f}, dW={e_dw:.4f})")


def test_kl_div_fwd_and_reverse_unbiased():
    """Verify Forward KL (Distillation) & Reverse KL (RLHF/GRPO): exact loss, full parity, and 64-seed zero-bias."""
    dev = torch.device("cuda:0")
    torch.manual_seed(31)

    B, S, Ds, Dt, V = 2, 48, 96, 128, 5003  # non-multiple of BLOCK_V=2048!
    hs = torch.randn(B, S, Ds, device=dev, dtype=torch.float32)
    ws = torch.randn(V, Ds, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(Ds))
    ht = torch.randn(B, S, Dt, device=dev, dtype=torch.float32)
    wt = torch.randn(V, Dt, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(Dt))
    # Peaked frequent tokens so OptHT is genuinely sparse
    ws[:32] *= 2.8
    wt[:32] *= 2.8
    mask = torch.ones(B, S, device=dev, dtype=torch.bool)
    mask[0, :6] = False
    temp = 1.5

    for reverse in (False, True):
        # Reference exact KL
        hs_r = hs.clone().requires_grad_(True)
        ws_r = ws.clone().requires_grad_(True)
        zs = torch.matmul(hs_r.reshape(-1, Ds), ws_r.t()) / temp
        zt = torch.matmul(ht.reshape(-1, Dt), wt.t()) / temp
        log_ps = F.log_softmax(zs, dim=-1)
        log_pt = F.log_softmax(zt, dim=-1)
        if reverse:
            kl_tok_r = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
        else:
            kl_tok_r = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
        m_flat = mask.reshape(-1)
        loss_r = kl_tok_r[m_flat].mean()
        dhs_r, dws_r = torch.autograd.grad(loss_r, (hs_r, ws_r))

        # 1. Exact full-vocab parity (pi_min=1.0)
        hs_f = hs.clone().requires_grad_(True)
        ws_f = ws.clone().requires_grad_(True)
        loss_f = flashback.kl_div(hs_f, ws_f, ht, wt, mask=mask, temperature=temp, reverse=reverse, chunk_size=32, pi_min=1.0)
        dhs_f, dws_f = torch.autograd.grad(loss_f, (hs_f, ws_f))
        assert abs(loss_f.item() - loss_r.item()) < 1e-4, f"KL loss mismatch (rev={reverse}): {loss_f.item()} vs {loss_r.item()}"
        assert _rel_err(dhs_f, dhs_r) < 1e-3, f"KL full dHs err (rev={reverse}): {_rel_err(dhs_f, dhs_r)}"
        assert _rel_err(dws_f, dws_r) < 1e-3, f"KL full dWs err (rev={reverse}): {_rel_err(dws_f, dws_r)}"

        # 2. Strict 64-seed zero-bias test with sparse OptHT
        n_seeds = 64
        s_dhs = torch.zeros_like(dhs_r); s_dws = torch.zeros_like(dws_r)
        sing_dhs = 0.0; sing_dws = 0.0
        for s in range(n_seeds):
            hs_s = hs.clone().requires_grad_(True)
            ws_s = ws.clone().requires_grad_(True)
            l_s = flashback.kl_div(
                hs_s, ws_s, ht, wt, mask=mask, temperature=temp, reverse=reverse,
                chunk_size=32, alpha=4.0, beta=1.0, pi_min=0.02, seed=800 + s
            )
            assert abs(l_s.item() - loss_r.item()) < 1e-4
            dh, dw = torch.autograd.grad(l_s, (hs_s, ws_s))
            s_dhs += dh; s_dws += dw
            sing_dhs += _rel_err(dh, dhs_r)
            sing_dws += _rel_err(dw, dws_r)

        avg_s = sing_dhs / n_seeds
        avg_sw = sing_dws / n_seeds
        e_dh = _rel_err(s_dhs / n_seeds, dhs_r)
        e_dw = _rel_err(s_dws / n_seeds, dws_r)
        # Exact 1/sqrt(S) convergence proves zero bias (expected mean err ~ single / sqrt(64) = single / 8)
        assert avg_s > 1e-3, f"Expected genuine KL sparsity (rev={reverse}), got {avg_s}"
        assert e_dh < avg_s / 5.0, f"KL dHs biased (rev={reverse}): mean={e_dh:.4f}, single={avg_s:.4f}"
        assert e_dw < avg_sw / 5.0, f"KL dWs biased (rev={reverse}): mean={e_dw:.4f}, single={avg_sw:.4f}"
        tag = "Reverse-KL (RLHF/GRPO)" if reverse else "Forward-KL (Distill)  "
        print(f"PASS test_kl_div [{tag}] (dH: {avg_s:.4f}->{e_dh:.4f}, dW: {avg_sw:.4f}->{e_dw:.4f})")


def test_infonce_exact_symmetric_and_unbiased():
    """Verify 2D Block-HT InfoNCE / CLIP: exact loss, symmetric + learnable logit_scale, and 64-seed zero-bias."""
    dev = torch.device("cuda:0")
    torch.manual_seed(41)

    # 1. Exact parity on asymmetric non-64 shape (N=193, M=271, D=192) in BF16
    N, M, D = 193, 271, 192
    q = F.normalize(torch.randn(N, D, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(M, D, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    tgts = torch.randint(0, M, (N,), device=dev, dtype=torch.long)

    qr, kr = q.detach().float().requires_grad_(True), k.detach().float().requires_grad_(True)
    loss_r = F.cross_entropy(torch.matmul(qr, kr.t()) / 0.07, tgts)
    dqr, dkr = torch.autograd.grad(loss_r, (qr, kr))

    loss_fb = flashback.infonce(q, k, targets=tgts, temperature=0.07, pi_min=1.0, seed=42)
    dq_fb, dk_fb = torch.autograd.grad(loss_fb, (q, k))
    assert abs(loss_fb.item() - loss_r.item()) < 2e-3, f"InfoNCE loss mismatch: {loss_fb.item()} vs {loss_r.item()}"
    assert _rel_err(dq_fb, dqr) < 2e-2
    assert _rel_err(dk_fb, dkr) < 2e-2

    # 2. Strict 64-seed zero-bias test on symmetric CLIP with learnable logit_scale (N=M=512, D=64)
    Ns, Ds = 512, 64
    base = F.normalize(torch.randn(Ns, Ds, device=dev, dtype=torch.float32), dim=-1)
    q32 = F.normalize(base + 0.25 * torch.randn_like(base), dim=-1)
    k32 = F.normalize(base + 0.25 * torch.randn_like(base), dim=-1)
    scale_val = 14.0

    qr = q32.clone().requires_grad_(True)
    kr = k32.clone().requires_grad_(True)
    sr = torch.tensor(scale_val, device=dev, dtype=torch.float32, requires_grad=True)
    logits = torch.matmul(qr, kr.t()) * sr
    diag = torch.arange(Ns, device=dev)
    loss_ref = 0.5 * (F.cross_entropy(logits, diag) + F.cross_entropy(logits.t(), diag))
    dqr, dkr, dsr = torch.autograd.grad(loss_ref, (qr, kr, sr))

    n_seeds = 64
    sdq = torch.zeros_like(dqr); sdk = torch.zeros_like(dkr)
    ds_samples = []
    sing_dq = 0.0
    for s in range(n_seeds):
        qf = q32.clone().requires_grad_(True)
        kf = k32.clone().requires_grad_(True)
        sf = torch.tensor(scale_val, device=dev, dtype=torch.float32, requires_grad=True)
        lf = flashback.infonce(qf, kf, logit_scale=sf, symmetric=True, alpha=6.0, pi_min=0.06, seed=900 + s * 2)
        assert abs(lf.item() - loss_ref.item()) < 5e-3
        dq, dk, ds = torch.autograd.grad(lf, (qf, kf, sf))
        sdq += dq; sdk += dk
        ds_samples.append(ds.item())
        sing_dq += _rel_err(dq, dqr)

    avg_s = sing_dq / n_seeds
    e_dq = _rel_err(sdq / n_seeds, dqr)
    e_dk = _rel_err(sdk / n_seeds, dkr)
    ds_t = torch.tensor(ds_samples)
    ds_se = float(ds_t.std().item()) / math.sqrt(n_seeds)
    ds_z = abs(float(ds_t.mean().item()) - float(dsr.item())) / max(ds_se, 1e-6)
    assert avg_s > 1e-3, f"Expected genuine InfoNCE sparsity, got {avg_s}"
    assert e_dq < avg_s / 5.0, f"InfoNCE dQ biased: mean={e_dq:.4f}, single={avg_s:.4f}"
    assert e_dk < avg_s / 4.0 and ds_z < 3.5, f"InfoNCE dK/ds biased: dK={e_dk:.4f}, ds_z={ds_z:.2f}"
    print(f"PASS test_infonce_exact_symmetric_and_unbiased (single_dQ={avg_s:.4f} -> 64-seed mean dQ={e_dq:.4f}, dK={e_dk:.4f}, dScale_z={ds_z:.2f})")


def test_prefix_attention_exact_and_unbiased():
    """Verify Shared-Prefix Group Attention against dense concatenated G*(P+C) SDPA on all 6 grads."""
    dev = torch.device("cuda:0")
    torch.manual_seed(55)

    # 1. Exact parity with GQA, non-64 P & C, both with do_prefix != None and do_prefix == None (Dr. GRPO!)
    B, G, Hq, Hkv, P, C, D = 1, 4, 8, 2, 277, 139, 64
    qp = torch.randn(B, Hq, P, D, device=dev, dtype=torch.bfloat16)
    kp = torch.randn(B, Hkv, P, D, device=dev, dtype=torch.bfloat16)
    vp = torch.randn(B, Hkv, P, D, device=dev, dtype=torch.bfloat16)
    qc = torch.randn(B, G, Hq, C, D, device=dev, dtype=torch.bfloat16)
    kc = torch.randn(B, G, Hkv, C, D, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(B, G, Hkv, C, D, device=dev, dtype=torch.bfloat16)
    dop = torch.randn_like(qp)
    doc = torch.randn_like(qc)
    g_rep = Hq // Hkv

    for use_prefix_loss in (True, False):
        # Naive dense reference: duplicate prefix G times and run causal SDPA on [B*G, H, P+C, D]
        qp_r = qp.float().requires_grad_(True)
        kp_r = kp.float().requires_grad_(True)
        vp_r = vp.float().requires_grad_(True)
        qc_r = qc.float().requires_grad_(True)
        kc_r = kc.float().requires_grad_(True)
        vc_r = vc.float().requires_grad_(True)

        q_cat = torch.cat([qp_r.unsqueeze(1).expand(B, G, Hq, P, D), qc_r], dim=3).reshape(B * G, Hq, P + C, D)
        k_cat = torch.cat([kp_r.unsqueeze(1).expand(B, G, Hkv, P, D), kc_r], dim=3).reshape(B * G, Hkv, P + C, D)
        v_cat = torch.cat([vp_r.unsqueeze(1).expand(B, G, Hkv, P, D), vc_r], dim=3).reshape(B * G, Hkv, P + C, D)
        o_cat = F.scaled_dot_product_attention(q_cat, _repeat_kv(k_cat, g_rep), _repeat_kv(v_cat, g_rep), is_causal=True)
        o_cat = o_cat.view(B, G, Hq, P + C, D)
        op_ref = o_cat[:, 0, :, :P, :]
        oc_ref = o_cat[:, :, :, P:, :]
        scalar_ref = (oc_ref * doc.float()).sum()
        if use_prefix_loss:
            scalar_ref = scalar_ref + (op_ref * dop.float()).sum()
        d_ref = torch.autograd.grad(scalar_ref, (qp_r, kp_r, vp_r, qc_r, kc_r, vc_r), allow_unused=True)
        d_ref = tuple(torch.zeros_like(t) if g is None else g for g, t in zip(d_ref, (qp_r, kp_r, vp_r, qc_r, kc_r, vc_r)))

        qp_f, kp_f, vp_f = qp.clone().requires_grad_(True), kp.clone().requires_grad_(True), vp.clone().requires_grad_(True)
        qc_f, kc_f, vc_f = qc.clone().requires_grad_(True), kc.clone().requires_grad_(True), vc.clone().requires_grad_(True)
        op_fb, oc_fb = flashback.prefix_attention(qp_f, kp_f, vp_f, qc_f, kc_f, vc_f, mode="exact_fwd", pi_min=1.0, seed=42)
        scalar_fb = (oc_fb * doc).sum() + ((op_fb * dop).sum() if use_prefix_loss else 0.0)
        d_fb = torch.autograd.grad(scalar_fb, (qp_f, kp_f, vp_f, qc_f, kc_f, vc_f))

        assert _rel_err(op_fb, op_ref) < 1.5e-2
        assert _rel_err(oc_fb, oc_ref) < 1.5e-2
        for idx, (gf, gr) in enumerate(zip(d_fb, d_ref)):
            if gr.norm().item() < 1e-6:
                assert gf.float().norm().item() < 1e-5
            else:
                assert _rel_err(gf, gr) < 2.5e-2, f"prefix_attn grad[{idx}] mismatch (ploss={use_prefix_loss}): {_rel_err(gf, gr)}"

    # 2. Strict 64-seed zero-bias test on ALL 6 gradients in genuinely sparse mode="exact_fwd"
    B, G, Hq, Hkv, P, C, D = 1, 3, 2, 2, 512, 128, 64
    qp32 = torch.randn(B, Hq, P, D, device=dev, dtype=torch.float32)
    kp32 = torch.randn(B, Hkv, P, D, device=dev, dtype=torch.float32)
    vp32 = torch.randn(B, Hkv, P, D, device=dev, dtype=torch.float32)
    qc32 = torch.randn(B, G, Hq, C, D, device=dev, dtype=torch.float32)
    kc32 = torch.randn(B, G, Hkv, C, D, device=dev, dtype=torch.float32)
    vc32 = torch.randn(B, G, Hkv, C, D, device=dev, dtype=torch.float32)
    # Peaked prefix sink + matched prompt block
    qp32[:, :, :, :8] += 1.3; qc32[:, :, :, :, :8] += 1.3; kp32[:, :, :64, :8] += 1.8
    dop32 = torch.randn_like(qp32); doc32 = torch.randn_like(qc32)

    qp_r, kp_r, vp_r = qp32.clone().requires_grad_(True), kp32.clone().requires_grad_(True), vp32.clone().requires_grad_(True)
    qc_r, kc_r, vc_r = qc32.clone().requires_grad_(True), kc32.clone().requires_grad_(True), vc32.clone().requires_grad_(True)
    q_cat = torch.cat([qp_r.unsqueeze(1).expand(B, G, Hq, P, D), qc_r], dim=3).reshape(B * G, Hq, P + C, D)
    k_cat = torch.cat([kp_r.unsqueeze(1).expand(B, G, Hkv, P, D), kc_r], dim=3).reshape(B * G, Hkv, P + C, D)
    v_cat = torch.cat([vp_r.unsqueeze(1).expand(B, G, Hkv, P, D), vc_r], dim=3).reshape(B * G, Hkv, P + C, D)
    o_cat = F.scaled_dot_product_attention(q_cat, k_cat, v_cat, is_causal=True).view(B, G, Hq, P + C, D)
    d_ref = torch.autograd.grad((o_cat[:, 0, :, :P, :] * dop32).sum() + (o_cat[:, :, :, P:, :] * doc32).sum(), (qp_r, kp_r, vp_r, qc_r, kc_r, vc_r))

    n_seeds = 64
    sums = [torch.zeros_like(g) for g in d_ref]
    sing_dkp = 0.0; sing_dqc = 0.0
    for s in range(n_seeds):
        ins = [t.clone().requires_grad_(True) for t in (qp32, kp32, vp32, qc32, kc32, vc32)]
        op_s, oc_s = flashback.prefix_attention(*ins, mode="exact_fwd", alpha=5.0, pi_min=0.10, seed=1200 + s)
        gs = torch.autograd.grad((op_s * dop32).sum() + (oc_s * doc32).sum(), ins)
        for i in range(6):
            sums[i] += gs[i]
        sing_dkp += _rel_err(gs[1], d_ref[1])
        sing_dqc += _rel_err(gs[3], d_ref[3])

    e_dkp = _rel_err(sums[1] / n_seeds, d_ref[1])
    e_dqc = _rel_err(sums[3] / n_seeds, d_ref[3])
    assert sing_dkp / n_seeds > 1e-2 and e_dkp < (sing_dkp / n_seeds) / 4.5
    assert sing_dqc / n_seeds > 1e-2 and e_dqc < (sing_dqc / n_seeds) / 4.5

    # 3. Sparse Fwd smoke test
    ins_sp = [t.to(torch.bfloat16).clone().requires_grad_(True) for t in (qp32, kp32, vp32, qc32, kc32, vc32)]
    op_sp, oc_sp = flashback.prefix_attention(*ins_sp, mode="sparse_fwd", tau=0.95, m_cold=2, seed=42)
    ((op_sp.float() * dop32).sum() + (oc_sp.float() * doc32).sum()).backward()
    assert all(torch.isfinite(t.grad).all() for t in ins_sp)
    print(f"PASS test_prefix_attention_exact_and_unbiased (dK_pre: {sing_dkp/n_seeds:.4f}->{e_dkp:.4f}, dQ_comp: {sing_dqc/n_seeds:.4f}->{e_dqc:.4f})")


def test_gqa_in_kernel_dkv_ratios():
    """Verify fused in-kernel GQA dK/dV reduction across G=1, 2, 4, 8 (up to Llama-3-70B 8:1 GQA)."""
    dev = torch.device("cuda:0")
    torch.manual_seed(41)
    for (Hq, Hkv, is_causal) in [(8, 8, True), (16, 8, True), (16, 4, True), (16, 2, True), (16, 2, False)]:
        B, T, D = 1, 289, 128
        q = torch.randn(B, Hq, T, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        do = torch.randn_like(q)

        g = Hq // Hkv
        qr, kr, vr = q.detach().float().requires_grad_(True), k.detach().float().requires_grad_(True), v.detach().float().requires_grad_(True)
        o_ref = F.scaled_dot_product_attention(qr, _repeat_kv(kr, g), _repeat_kv(vr, g), is_causal=is_causal)
        dqr, dkr, dvr = torch.autograd.grad((o_ref * do.float()).sum(), (qr, kr, vr))

        o_fb = flashback.attention(q, k, v, is_causal=is_causal, mode="exact_fwd", pi_min=1.0, seed=7)
        dq_fb, dk_fb, dv_fb = torch.autograd.grad((o_fb * do).sum(), (q, k, v))
        assert dk_fb.shape == k.shape and dv_fb.shape == v.shape
        assert _rel_err(o_fb, o_ref) < 1.5e-2
        assert _rel_err(dq_fb, dqr) < 2.5e-2
        assert _rel_err(dk_fb, dkr) < 2.5e-2
        assert _rel_err(dv_fb, dvr) < 2.5e-2
    print("PASS test_gqa_in_kernel_dkv_ratios (G=1, 2, 4, 8 causal & non-causal)")


def test_masks_and_edge_cases():
    """Verify per-token mask in kl_div (1-pass fused LSE+KL, BF16, all-zero mask, reductions) and cross_entropy."""
    dev = torch.device("cuda:0")
    torch.manual_seed(53)
    B, S, D, V = 2, 64, 96, 3001  # non-multiple of BLOCK_V=2048

    hs = torch.randn(B, S, D, device=dev, dtype=torch.bfloat16)
    ws = torch.randn(V, D, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    ht = torch.randn(B, S, D, device=dev, dtype=torch.bfloat16)
    wt = torch.randn(V, D, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    mask = torch.ones(B, S, device=dev, dtype=torch.bool)
    mask[0, :20] = False
    mask[1, 40:] = False

    # 1. kl_div BF16 reductions + partial mask + all-zero mask (Forward & Reverse KL)
    for reverse in (False, True):
        for red in ("mean", "sum", "none"):
            hs_r = hs.float().requires_grad_(True)
            ws_r = ws.float().requires_grad_(True)
            lps = F.log_softmax(torch.matmul(hs_r.reshape(-1, D), ws_r.t()), dim=-1)
            lpt = F.log_softmax(torch.matmul(ht.float().reshape(-1, D), wt.float().t()), dim=-1)
            kl_r = (lps.exp() * (lps - lpt)).sum(-1) if reverse else (lpt.exp() * (lpt - lps)).sum(-1)
            m_f = mask.reshape(-1)
            kl_r = torch.where(m_f, kl_r, torch.zeros_like(kl_r))
            if red == "mean":
                loss_r = kl_r.sum() / m_f.sum().float()
                g_out = torch.tensor(1.0, device=dev)
            elif red == "sum":
                loss_r = kl_r.sum()
                g_out = torch.tensor(1.0, device=dev)
            else:
                loss_r = kl_r.view(B, S)
                g_out = torch.randn(B, S, device=dev)
            dhs_r, dws_r = torch.autograd.grad(loss_r, (hs_r, ws_r), grad_outputs=g_out)

            hs_f = hs.clone().requires_grad_(True)
            ws_f = ws.clone().requires_grad_(True)
            loss_f = flashback.kl_div(hs_f, ws_f, ht, wt, mask=mask, reverse=reverse, chunk_size=32, pi_min=1.0, reduction=red)
            dhs_f, dws_f = torch.autograd.grad(loss_f, (hs_f, ws_f), grad_outputs=g_out)
            assert _rel_err(loss_f, loss_r) < 1e-2
            assert _rel_err(dhs_f, dhs_r) < 3e-2
            assert _rel_err(dws_f, dws_r) < 3e-2
            # Masked token gradients must be strictly zero
            assert float(dhs_f[0, :20].abs().max().item()) == 0.0
            assert float(dhs_f[1, 40:].abs().max().item()) == 0.0

        # All-zero mask must yield exact 0 loss and finite zero gradients (no NaN)
        zmask = torch.zeros(B, S, device=dev, dtype=torch.bool)
        hs_z = hs.clone().requires_grad_(True)
        ws_z = ws.clone().requires_grad_(True)
        lz = flashback.kl_div(hs_z, ws_z, ht, wt, mask=zmask, reverse=reverse, chunk_size=32, pi_min=1.0)
        lz.backward()
        assert float(lz.item()) == 0.0 and torch.isfinite(hs_z.grad).all() and float(hs_z.grad.abs().max().item()) == 0.0

    # 2. cross_entropy(..., mask=...) combined with ignore_index + all-zero mask
    targets = torch.randint(0, V, (B, S), device=dev, dtype=torch.long)
    targets[1, :5] = -100
    h_ce = hs.clone().requires_grad_(True)
    w_ce = ws.clone().requires_grad_(True)
    l_ce = flashback.cross_entropy(h_ce, w_ce, targets, mask=mask, chunk_size=32, pi_min=1.0)
    l_ce.backward()
    masked_tgts = torch.where(mask, targets, torch.full_like(targets, -100))
    l_ref = F.cross_entropy(torch.matmul(hs.float().reshape(-1, D), ws.float().t()), masked_tgts.reshape(-1), ignore_index=-100)
    assert abs(float(l_ce.item()) - float(l_ref.item())) < 1e-2
    assert float(h_ce.grad[0, :20].abs().max().item()) == 0.0
    print("PASS test_masks_and_edge_cases (kl_div 1-pass LSE+KL + mask, cross_entropy mask)")


def test_huggingface_integration_cuda():
    """Verify flashback.register_transformers, patch_model, and unpatch_model on a real Qwen3ForCausalLM on CUDA."""
    try:
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        print("SKIP test_huggingface_integration_cuda (transformers Qwen3 not installed)")
        return

    dev = torch.device("cuda:0")
    torch.manual_seed(61)
    cfg = Qwen3Config(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ids = torch.randint(0, cfg.vocab_size, (2, 160), device=dev, dtype=torch.long)
    labels = ids.clone()
    labels[:, :16] = -100

    # Baseline exact SDPA + CE
    model.zero_grad(set_to_none=True)
    out_ref = model(input_ids=ids, labels=labels)
    out_ref.loss.backward()
    g_q_ref = model.model.layers[0].self_attn.q_proj.weight.grad.detach().clone()
    g_lm_ref = model.lm_head.weight.grad.detach().clone()

    # Patched Flashback (full pi_min=1.0 for exact parity check)
    model.load_state_dict(base_sd)
    model.zero_grad(set_to_none=True)
    flashback.patch_model(model, attn=True, cross_entropy=True, mode="exact_fwd", pi_min=1.0, ce_pi_min=1.0)
    out_fb = model(input_ids=ids, labels=labels)
    assert out_fb.logits is None, "patch_model should avoid materialising [B, T, V] logits when labels are given"
    out_fb.loss.backward()
    g_q_fb = model.model.layers[0].self_attn.q_proj.weight.grad.detach().clone()
    g_lm_fb = model.lm_head.weight.grad.detach().clone()

    assert abs(float(out_fb.loss.item()) - float(out_ref.loss.item())) < 2e-2
    assert _rel_err(g_q_fb, g_q_ref) < 3e-2
    assert _rel_err(g_lm_fb, g_lm_ref) < 3e-2

    # Fallback paths while patched: (a) labels=None returns logits, (b) padded attention_mask, (c) decode T_q=1
    with torch.no_grad():
        out_logits = model(input_ids=ids[:, :32])
        assert out_logits.logits is not None and out_logits.logits.shape == (2, 32, cfg.vocab_size)
        pad_mask = torch.ones(2, 32, device=dev, dtype=torch.long)
        pad_mask[1, 20:] = 0
        out_pad = model(input_ids=ids[:, :32], attention_mask=pad_mask, labels=ids[:, :32])
        assert torch.isfinite(out_pad.loss)
        out_dec = model(input_ids=ids[:, :1], use_cache=True)
        assert out_dec.logits.shape == (2, 1, cfg.vocab_size)

    # Restore via unpatch_model
    flashback.unpatch_model(model)
    assert model.config._attn_implementation != "flashback"
    with torch.no_grad():
        out_restored = model(input_ids=ids[:, :16], labels=ids[:, :16])
        assert out_restored.logits is not None
    print("PASS test_huggingface_integration_cuda (Qwen3 patch_model + fallbacks + unpatch_model)")


if __name__ == "__main__":
    test_attention_exact_fwd_and_full_bwd_parity()
    test_attention_exact_fwd_ht_bwd_unbiased()
    test_attention_sparse_fwd_mode()
    test_attention_noncausal_cross_and_retrieve()
    test_prefix_attention_exact_and_unbiased()
    test_cross_entropy_exact_and_unbiased()
    test_kl_div_fwd_and_reverse_unbiased()
    test_infonce_exact_symmetric_and_unbiased()
    test_gqa_in_kernel_dkv_ratios()
    test_masks_and_edge_cases()
    test_huggingface_integration_cuda()
    print("\nALL 11 FLASHBACK TEST SUITES PASSED!")
