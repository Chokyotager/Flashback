"""Unit and unbiasedness tests for Flashback Attention and Cross-Entropy."""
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
    """Verify exact forward parity and exact backward parity (pi_min=1.0) across GQA, dtypes, and non-64 T."""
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

        # Reference
        qr = q.detach().float().requires_grad_(True)
        kr = k.detach().float().requires_grad_(True)
        vr = v.detach().float().requires_grad_(True)
        g = Hq // Hkv
        or_ = F.scaled_dot_product_attention(qr, _repeat_kv(kr, g), _repeat_kv(vr, g), is_causal=True)
        dqr, dkr, dvr = torch.autograd.grad((or_ * do.float()).sum(), (qr, kr, vr))

        # Flashback exact_fwd with pi_min=1.0 (all causal blocks active)
        o_fb = flashback.attention(q, k, v, mode="exact_fwd", pi_min=1.0, seed=42)
        dq_fb, dk_fb, dv_fb = torch.autograd.grad((o_fb * do).sum(), (q, k, v))

        e_o = _rel_err(o_fb, or_)
        e_dq = _rel_err(dq_fb, dqr)
        e_dk = _rel_err(dk_fb, dkr)
        e_dv = _rel_err(dv_fb, dvr)
        assert e_o < tol_fwd, f"Fwd mismatch ({dtype}, T={T}): {e_o}"
        assert e_dq < tol_bwd, f"dQ mismatch ({dtype}, T={T}): {e_dq}"
        assert e_dk < tol_bwd, f"dK mismatch ({dtype}, T={T}): {e_dk}"
        assert e_dv < tol_bwd, f"dV mismatch ({dtype}, T={T}): {e_dv}"
    print("PASS test_attention_exact_fwd_and_full_bwd_parity")


def test_attention_exact_fwd_ht_bwd_unbiased():
    """Verify strict zero-bias of Block-HT backward (E[dQ]=dQ, E[dK]=dK, E[dV]=dV) with & without K-mean CV."""
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    B, Hq, Hkv, T, D = 1, 4, 2, 512, 64
    # Create realistic peaked attention (sink + local + sparse distant peaks) with non-zero K mean
    q = torch.randn(B, Hq, T, D, device=dev, dtype=torch.float32) * 1.2
    k = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.float32) * 1.2 + 0.6
    k[:, :, 0, :] *= 2.5  # sink token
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
            qf = q.clone().requires_grad_(True)
            kf = k.clone().requires_grad_(True)
            vf = v.clone().requires_grad_(True)
            o = flashback.attention(
                qf, kf, vf, mode="exact_fwd", alpha=6.0, pi_min=0.08, use_kmean_cv=use_cv, seed=100 + s
            )
            dq, dk, dv = torch.autograd.grad((o * do).sum(), (qf, kf, vf))
            sum_dq += dq
            sum_dk += dk
            sum_dv += dv

        e_dq = _rel_err(sum_dq / n_seeds, dq_ref)
        e_dk = _rel_err(sum_dk / n_seeds, dk_ref)
        e_dv = _rel_err(sum_dv / n_seeds, dv_ref)
        assert e_dq < 0.04, f"dQ biased (use_cv={use_cv}): {e_dq}"
        assert e_dk < 0.04, f"dK biased (use_cv={use_cv}): {e_dk}"
        assert e_dv < 0.03, f"dV biased (use_cv={use_cv}): {e_dv}"
    print("PASS test_attention_exact_fwd_ht_bwd_unbiased")


def test_attention_sparse_fwd_mode():
    """Verify mode='sparse_fwd' matches exact at tau=1.0 and runs cleanly at tau=0.95 with GQA."""
    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    B, Hq, Hkv, T, D = 1, 8, 2, 512, 128
    q = torch.randn(B, Hq, T, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.bfloat16)
    k[:, :, 0, :] *= 3.0
    v = torch.randn(B, Hkv, T, D, device=dev, dtype=torch.bfloat16)
    do = torch.randn(B, Hq, T, D, device=dev, dtype=torch.bfloat16)

    g = Hq // Hkv
    qr = q.float().requires_grad_(True)
    kr = k.float().requires_grad_(True)
    vr = v.float().requires_grad_(True)
    o_ref = F.scaled_dot_product_attention(qr, _repeat_kv(kr, g), _repeat_kv(vr, g), is_causal=True)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad((o_ref * do.float()).sum(), (qr, kr, vr))

    # tau=1.0, use_ht_fwd=False -> exact all-blocks match
    qf = q.clone().requires_grad_(True)
    kf = k.clone().requires_grad_(True)
    vf = v.clone().requires_grad_(True)
    o_full = flashback.attention(qf, kf, vf, mode="sparse_fwd", tau=1.0, m_cold=0, use_ht_fwd=False, seed=42)
    dq_f, dk_f, dv_f = torch.autograd.grad((o_full * do).sum(), (qf, kf, vf))
    assert _rel_err(o_full, o_ref) < 1.5e-2
    assert _rel_err(dq_f, dq_ref) < 2.5e-2
    assert _rel_err(dk_f, dk_ref) < 2.5e-2
    assert _rel_err(dv_f, dv_ref) < 2.5e-2

    # Sparse tau=0.95 + m_cold=2 HT
    qs = q.clone().requires_grad_(True)
    ks = k.clone().requires_grad_(True)
    vs = v.clone().requires_grad_(True)
    o_sp = flashback.attention(qs, ks, vs, mode="sparse_fwd", tau=0.95, m_cold=2, use_ht_fwd=True)
    dq_s, dk_s, dv_s = torch.autograd.grad((o_sp * do).sum(), (qs, ks, vs))
    assert torch.isfinite(o_sp).all() and torch.isfinite(dq_s).all() and torch.isfinite(dk_s).all() and torch.isfinite(dv_s).all()
    assert _rel_err(o_sp, o_ref) < 0.20
    print("PASS test_attention_sparse_fwd_mode")


def test_cross_entropy_exact_and_unbiased():
    """Verify ExHT Cross-Entropy: exact loss, exact full-bwd parity (pi_min=1), and strict zero-bias."""
    dev = torch.device("cuda:0")
    torch.manual_seed(21)

    B, S, D, V = 2, 128, 128, 4096
    # Zipfian-like logits with realistic concentration
    h = torch.randn(B, S, D, device=dev, dtype=torch.bfloat16)
    w = torch.randn(V, D, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    # Boost top-64 frequent tokens so probabilities are skewed
    w[:64] *= 2.5
    targets = torch.randint(0, V, (B, S), device=dev, dtype=torch.long)
    targets[0, :5] = -100  # test ignore_index

    # Reference exact CE (using BF16 logits cast to FP32, matching exact chunked forward)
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

        # Full pi_min=1.0 parity
        hf = h.detach().clone().requires_grad_(True)
        wf = w.detach().clone().requires_grad_(True)
        loss_f = flashback.cross_entropy(
            hf, wf, targets, chunk_size=64, pi_min=1.0, reduction=red, seed=42
        )
        dhf, dwf = torch.autograd.grad(loss_f, (hf, wf), grad_outputs=g_out)
        assert _rel_err(loss_f, loss_r) < 1e-4, f"Loss mismatch ({red}): {_rel_err(loss_f, loss_r)}"
        assert _rel_err(dhf, dhr) < 2e-2, f"dH mismatch ({red}): {_rel_err(dhf, dhr)}"
        assert _rel_err(dwf, dwr) < 2e-2, f"dW mismatch ({red}): {_rel_err(dwf, dwr)}"

    # Strict zero-bias Monte Carlo test in FP32 with genuinely sparse OptHT (V=16384, alpha=4, pi_min=0.02)
    V_sp = 16384
    h32 = torch.randn(1, 64, D, device=dev, dtype=torch.float32)
    w32 = torch.randn(V_sp, D, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(D))
    w32[:32] *= 3.0  # concentrated frequent tokens so >90% vocab has small pi_v
    tgts_sp = torch.randint(0, 256, (1, 64), device=dev, dtype=torch.long)
    tgts_sp[0, :3] = -100

    hr = h32.clone().requires_grad_(True)
    wr = w32.clone().requires_grad_(True)
    loss_ref = F.cross_entropy(torch.matmul(hr.reshape(-1, D), wr.t()), tgts_sp.reshape(-1), ignore_index=-100)
    dh_ref, dw_ref = torch.autograd.grad(loss_ref, (hr, wr))

    n_seeds = 64
    sum_dh = torch.zeros_like(dh_ref)
    sum_dw = torch.zeros_like(dw_ref)
    single_err_dh = 0.0
    for s in range(n_seeds):
        hf = h32.clone().requires_grad_(True)
        wf = w32.clone().requires_grad_(True)
        loss_f = flashback.cross_entropy(
            hf, wf, tgts_sp, chunk_size=64, alpha=4.0, beta=1.0, pi_min=0.02, score_mode="p_sum", seed=500 + s
        )
        assert abs(loss_f.item() - loss_ref.item()) < 1e-5, f"Loss not exact: {loss_f.item()} vs {loss_ref.item()}"
        dh, dw = torch.autograd.grad(loss_f, (hf, wf))
        sum_dh += dh
        sum_dw += dw
        single_err_dh += _rel_err(dh, dh_ref)

    avg_single_dh = single_err_dh / n_seeds
    e_dh = _rel_err(sum_dh / n_seeds, dh_ref)
    e_dw = _rel_err(sum_dw / n_seeds, dw_ref)
    assert avg_single_dh > 1e-3, f"Expected genuine sparsity noise, got {avg_single_dh}"
    assert e_dh < avg_single_dh / 3.0 and e_dh < 0.03, f"dH biased: mean={e_dh}, single={avg_single_dh}"
    assert e_dw < 0.05, f"dW biased: {e_dw}"

    # Functional API smoke test on BF16
    hm = h.clone().requires_grad_(True)
    wm = w.clone().requires_grad_(True)
    lm = flashback.cross_entropy(hm, wm, targets, chunk_size=64)
    lm.backward()
    assert hm.grad is not None and wm.grad is not None
    print(f"PASS test_cross_entropy_exact_and_unbiased (single_dH={avg_single_dh:.4f} -> 64-seed mean dH={e_dh:.4f}, dW={e_dw:.4f})")


if __name__ == "__main__":
    test_attention_exact_fwd_and_full_bwd_parity()
    test_attention_exact_fwd_ht_bwd_unbiased()
    test_attention_sparse_fwd_mode()
    test_cross_entropy_exact_and_unbiased()
    print("\nALL FLASHBACK TESTS PASSED!")
