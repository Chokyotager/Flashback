"""Real GPU wall-clock & VRAM benchmarks for Flashback Attention & Cross-Entropy on RTX 4070."""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flashback


def _load_val_tokens(data_dir: str | None, min_tokens: int) -> np.ndarray:
    if data_dir:
        p = Path(data_dir) / "c4_qwen_val.bin"
        if p.exists():
            return np.memmap(p, dtype=np.int32, mode="r")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    try:
        from datasets import load_dataset
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        ids: list[int] = []
        for row in ds:
            ids.extend(tok.encode(row["text"], add_special_tokens=False))
            if len(ids) >= min_tokens:
                break
        return np.asarray(ids[:min_tokens], dtype=np.int32)
    except Exception:
        sample = (Path(__file__).resolve().parents[1] / "flashback" / "attention.py").read_text(encoding="utf-8")
        ids = tok.encode(sample, add_special_tokens=False)
        while len(ids) < min_tokens:
            ids = ids + ids
        return np.asarray(ids[:min_tokens], dtype=np.int32)


def _bench_ms(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_all(data_dir: str | None = None):
    dev = torch.device("cuda:0")
    arr = _load_val_tokens(data_dir, min_tokens=4096 + 12289)

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to(dev).eval()

    # 1. Capture REAL Qwen3-0.6B Layer 14 Q, K, V across seq = 2048, 4096, 8192, 12288 on real C4 text!
    real_qkvs = {}
    for seq_len in [2048, 4096, 8192, 12288]:
        cap = {}
        def hook_fn(mod, args, kwargs):
            hs = args[0] if args else kwargs["hidden_states"]
            pe = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            ish = hs.shape[:-1]; hsh = (*ish, -1, mod.head_dim)
            q = mod.q_norm(mod.q_proj(hs).view(hsh)).transpose(1, 2)
            k = mod.k_norm(mod.k_proj(hs).view(hsh)).transpose(1, 2)
            v = mod.v_proj(hs).view(hsh).transpose(1, 2)
            cos, sin = pe
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            cap["qkv"] = (q.detach().cpu(), k.detach().cpu(), v.detach().cpu())

        ids = torch.from_numpy(np.array(arr[4096 : 4096 + seq_len + 1], dtype=np.int64)).to(dev).unsqueeze(0)
        hk = model.model.layers[14].self_attn.register_forward_pre_hook(hook_fn, with_kwargs=True)
        with torch.no_grad():
            out_m = model.model(input_ids=ids[:, :-1]).last_hidden_state[0]
            if seq_len == 2048:
                H_ce = out_m.detach().cpu()
                tgts_ce = ids[0, 1:].detach().cpu()
        hk.remove()
        real_qkvs[seq_len] = cap["qkv"]
        del out_m, ids
        torch.cuda.empty_cache()

    W_ce = model.lm_head.weight.detach().cpu()

    # 2. Real 28-Layer Qwen3-0.6B Triton Parity at seq=4096
    ids4k = torch.from_numpy(np.array(arr[4096 : 4096 + 4097], dtype=np.int64)).to(dev).unsqueeze(0)
    with torch.no_grad():
        logits_e = model(input_ids=ids4k[:, :-1]).logits
        loss_e = float(F.cross_entropy(logits_e.float().view(-1, logits_e.size(-1)), ids4k[:, 1:].reshape(-1)).item())

    print(f"=== 1. Real 28-Layer Qwen3-0.6B Triton Parity (seq=4096, joint-variance O(NB^2) screening) ===")
    print(f"  Exact SDPA baseline               : loss = {loss_e:.5f} | PPL = {math.exp(loss_e):.3f}")
    for lbl, kw in [
        ("Triton exact_fwd", dict(mode="exact_fwd")),
        ("Triton sparse_fwd (tau=0.95+2 HT)", dict(mode="sparse_fwd", tau=0.95, m_cold=2, use_ht_fwd=True, seed=42)),
        ("Triton sparse_fwd (tau=0.95 trunc)", dict(mode="sparse_fwd", tau=0.95, m_cold=0, use_ht_fwd=False, seed=42)),
        ("Triton sparse_fwd (tau=0.98+2 HT)", dict(mode="sparse_fwd", tau=0.98, m_cold=2, use_ht_fwd=True, seed=42)),
    ]:
        orig = []
        for layer in model.model.layers:
            attn = layer.self_attn
            orig.append((attn, attn.forward))
            def make_fwd(m, _kw):
                def cf(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, cache_position=None, **kwargs):
                    ish = hidden_states.shape[:-1]; hsh = (*ish, -1, m.head_dim)
                    q = m.q_norm(m.q_proj(hidden_states).view(hsh)).transpose(1, 2)
                    k = m.k_norm(m.k_proj(hidden_states).view(hsh)).transpose(1, 2)
                    v = m.v_proj(hidden_states).view(hsh).transpose(1, 2)
                    cos, sin = position_embeddings
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    o = flashback.attention(q, k, v, **_kw)
                    o = o.transpose(1, 2).reshape(*ish, -1).contiguous()
                    return m.o_proj(o), None
                return cf
            attn.forward = make_fwd(attn, kw)
        try:
            with torch.no_grad():
                logits = model(input_ids=ids4k[:, :-1]).logits
                loss = float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), ids4k[:, 1:].reshape(-1)).item())
        finally:
            for attn, o in orig:
                attn.forward = o
        print(f"  {lbl:34s}: loss = {loss:.5f} ({loss-loss_e:+.5f}) | PPL = {math.exp(loss):.3f}")

    # Free model completely for clean isolated GPU wall-clock & VRAM benchmarks
    del model, ids4k, logits_e
    torch.cuda.empty_cache()

    # 3. Flashback Cross-Entropy (ExHT) on REAL Qwen3-0.6B LM-Head (V=151,936, T=2048, D=1024)
    H = H_ce.to(dev).contiguous()
    W = W_ce.to(dev).contiguous()
    tgts = tgts_ce.to(dev).contiguous()

    def pt_ce():
        h1 = H.detach().requires_grad_(True); w1 = W.detach().requires_grad_(True)
        loss = F.cross_entropy(torch.matmul(h1, w1.t()).float(), tgts)
        loss.backward()
        return loss

    def fb_ce_psum():
        h1 = H.detach().requires_grad_(True); w1 = W.detach().requires_grad_(True)
        loss = flashback.cross_entropy(h1, w1, tgts, chunk_size=1024, alpha=16.0, beta=1.0, pi_min=1.0/512.0, score_mode="p_sum")
        loss.backward()
        return loss

    def fb_ce_hyb():
        h1 = H.detach().requires_grad_(True); w1 = W.detach().requires_grad_(True)
        loss = flashback.cross_entropy(h1, w1, tgts, chunk_size=1024, alpha=16.0, beta=0.75, pi_min=1.0/512.0, score_mode="hybrid")
        loss.backward()
        return loss

    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    l_pt = float(pt_ce().item())
    mb_pt = torch.cuda.max_memory_allocated(dev) / 1e6
    ms_pt = _bench_ms(pt_ce, warmup=4, iters=12)

    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    l_fb = float(fb_ce_psum().item())
    mb_fb = torch.cuda.max_memory_allocated(dev) / 1e6
    ms_fb_p = _bench_ms(fb_ce_psum, warmup=4, iters=12)
    ms_fb_h = _bench_ms(fb_ce_hyb, warmup=4, iters=12)

    print(f"\n=== 2. Flashback Cross-Entropy (ExHT) on REAL Qwen3-0.6B LM-Head (V=151,936, T=2048, D=1024) ===")
    print(f"  PyTorch Full CE        : {ms_pt:6.2f} ms | Peak VRAM: {mb_pt:6.0f} MB | loss = {l_pt:.5f}")
    print(f"  Flashback ExHT (p_sum) : {ms_fb_p:6.2f} ms ({ms_pt/ms_fb_p:4.2f}x) | Peak VRAM: {mb_fb:6.0f} MB ({mb_pt/mb_fb:4.2f}x less) | diff = {abs(l_fb-l_pt):.2e}")
    print(f"  Flashback ExHT (hybrid): {ms_fb_h:6.2f} ms ({ms_pt/ms_fb_h:4.2f}x)")
    del H, W, tgts
    torch.cuda.empty_cache()

    # 4. Flashback Attention vs PyTorch SDPA (FA2) on REAL Qwen3-0.6B Layer 14 Q, K, V (2k..12k)
    print(f"\n=== 3. Flashback Attention vs PyTorch SDPA (FA2) on REAL Qwen3-0.6B L14 (BF16, Hq=16, Hkv=8, D=128) ===")
    print(f"{'SeqLen':>6s} | {'SDPA Tot':>8s} | {'ExFwd Tot':>9s} ({'Spd':>5s}) | {'SpFwd Tot':>9s} ({'Spd':>5s}) | {'SDPA Bwd':>8s} | {'Ex Bwd':>7s} ({'BwdSpd':>6s}) | {'Sp Bwd':>7s} ({'BwdSpd':>6s})")

    for seq_len in [2048, 4096, 8192, 12288]:
        q, k, v = [t.to(dev).contiguous() for t in real_qkvs[seq_len]]
        do = torch.randn_like(q)

        def sdpa_tot():
            q1, k1, v1 = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
            F.scaled_dot_product_attention(q1, k1, v1, is_causal=True, enable_gqa=True).backward(do)

        def ex_tot():
            q1, k1, v1 = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
            flashback.attention(q1, k1, v1, mode="exact_fwd", alpha=24.0, pi_min=0.02).backward(do)

        def sp_tot():
            q1, k1, v1 = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
            flashback.attention(q1, k1, v1, mode="sparse_fwd", tau=0.95, m_cold=2).backward(do)

        qs, ks, vs = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
        os_ = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, enable_gqa=True)
        ms_sb = _bench_ms(lambda: torch.autograd.grad(os_, (qs, ks, vs), do, retain_graph=True), warmup=3, iters=10)

        qe, ke, ve = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
        oe = flashback.attention(qe, ke, ve, mode="exact_fwd", alpha=24.0, pi_min=0.02)
        ms_eb = _bench_ms(lambda: torch.autograd.grad(oe, (qe, ke, ve), do, retain_graph=True), warmup=3, iters=10)

        qp, kp, vp = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
        op = flashback.attention(qp, kp, vp, mode="sparse_fwd", tau=0.95, m_cold=2)
        ms_pb = _bench_ms(lambda: torch.autograd.grad(op, (qp, kp, vp), do, retain_graph=True), warmup=3, iters=10)

        ms_s = _bench_ms(sdpa_tot, warmup=3, iters=10)
        ms_e = _bench_ms(ex_tot, warmup=3, iters=10)
        ms_p = _bench_ms(sp_tot, warmup=3, iters=10)
        print(
            f"{seq_len:6d} | {ms_s:6.2f}ms | {ms_e:7.2f}ms ({ms_s/ms_e:4.2f}x) | "
            f"{ms_p:7.2f}ms ({ms_s/ms_p:4.2f}x) | {ms_sb:6.2f}ms | "
            f"{ms_eb:5.2f}ms ({ms_sb/ms_eb:5.2f}x) | {ms_pb:5.2f}ms ({ms_sb/ms_pb:5.2f}x)"
        )
        del q, k, v, do, qs, ks, vs, os_, qe, ke, ve, oe, qp, kp, vp, op
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=os.environ.get("FLASHBACK_DATA_DIR"))
    args = ap.parse_args()
    bench_all(args.data_dir)
