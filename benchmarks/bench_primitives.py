"""GPU wall-clock & VRAM benchmarks for all generalised Flashback primitives:
  1. flashback.kl_div (Forward KL distillation & Reverse KL RLHF/GRPO, V=151,936, T=2048)
  2. flashback.infonce (CLIP symmetric InfoNCE, N=M=8192..32768, D=512)
  3. flashback.attention(is_causal=False) (Video DiT bidirectional locally-peaked 3D attn, 4k..12k)
  4. flashback.retrieve (Differentiable 32k/64k-slot memory retrieval)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flashback


def _bench_ms(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_kl_div(data_dir: str | None):
    dev = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to(dev).eval()

    T = 2048
    if data_dir and (Path(data_dir) / "c4_qwen_val.bin").exists():
        arr = np.memmap(Path(data_dir) / "c4_qwen_val.bin", dtype=np.int32, mode="r")
        ids = torch.from_numpy(np.array(arr[4096 : 4096 + T], dtype=np.int64)).to(dev).unsqueeze(0)
    else:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        txt = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
        enc = tok.encode(txt, add_special_tokens=False)
        while len(enc) < T:
            enc = enc + enc
        ids = torch.tensor(enc[:T], dtype=torch.long, device=dev).unsqueeze(0)

    with torch.no_grad():
        H_t = model.model(input_ids=ids).last_hidden_state[0].detach().contiguous()
        W_t = model.lm_head.weight.detach().contiguous()
    del model
    torch.cuda.empty_cache()

    # Realistic student = slightly perturbed teacher (mid-distillation / RLHF reference policy)
    torch.manual_seed(0)
    H_s = (H_t + 0.50 * torch.randn_like(H_t)).contiguous()
    W_s = (W_t + 0.01 * torch.randn_like(W_t)).contiguous()

    print("=== 1. flashback.kl_div (Distillation & RLHF/GRPO, V=151,936, T=2048, D=1024, BF16) ===")
    for reverse, label in [(False, "Forward KL (Distill)"), (True, "Reverse KL (RLHF/GRPO)")]:
        # PyTorch full KL baseline
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        def pt_kl():
            hs1 = H_s.detach().requires_grad_(True)
            ws1 = W_s.detach().requires_grad_(True)
            zs = torch.matmul(hs1, ws1.t()).float()
            with torch.no_grad():
                zt = torch.matmul(H_t, W_t.t()).float()
                log_pt = F.log_softmax(zt, dim=-1)
            log_ps = F.log_softmax(zs, dim=-1)
            if reverse:
                loss = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1).mean()
            else:
                loss = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).mean()
            loss.backward()
            return loss
        try:
            l_pt = float(pt_kl().item())
            mb_pt = torch.cuda.max_memory_allocated(dev) / 1e6
            ms_pt = _bench_ms(pt_kl, warmup=2, iters=6)
            pt_str = f"{ms_pt:6.2f} ms | VRAM {mb_pt:5.0f} MB"
        except torch.OutOfMemoryError:
            ms_pt, mb_pt, l_pt = float("nan"), float("nan"), float("nan")
            pt_str = "OOM (>12 GB)"
            torch.cuda.empty_cache()

        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        def fb_kl():
            hs1 = H_s.detach().requires_grad_(True)
            ws1 = W_s.detach().requires_grad_(True)
            loss = flashback.kl_div(hs1, ws1, H_t, W_t, reverse=reverse, chunk_size=1024, alpha=16.0, pi_min=1.0/512.0)
            loss.backward()
            return loss
        l_fb = float(fb_kl().item())
        mb_fb = torch.cuda.max_memory_allocated(dev) / 1e6
        ms_fb = _bench_ms(fb_kl, warmup=3, iters=10)
        spd = f"{ms_pt/ms_fb:4.2f}x" if not np.isnan(ms_pt) else "no-OOM"
        vram_r = f"{mb_pt/mb_fb:4.2f}x less" if not np.isnan(mb_pt) else "fits 12GB"
        print(f"  {label:24s} | PyTorch: {pt_str:25s} | Flashback: {ms_fb:6.2f} ms ({spd}) | VRAM {mb_fb:5.0f} MB ({vram_r}) | loss={l_fb:.4f} (diff={abs(l_fb-l_pt):.2e})")


def bench_infonce():
    dev = torch.device("cuda:0")
    print("\n=== 2. flashback.infonce (Symmetric CLIP InfoNCE, D=512, tau=0.05, BF16) ===")
    D = 512
    for N in [8192, 16384, 32768]:
        torch.manual_seed(42)
        base = F.normalize(torch.randn(N, D, device=dev, dtype=torch.float32), dim=-1)
        q = F.normalize(base + 0.35 * torch.randn_like(base), dim=-1).to(torch.bfloat16).contiguous()
        k = F.normalize(base + 0.35 * torch.randn_like(base), dim=-1).to(torch.bfloat16).contiguous()
        diag = torch.arange(N, device=dev)

        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        def pt_nce():
            q1, k1 = q.detach().requires_grad_(True), k.detach().requires_grad_(True)
            logits = (torch.matmul(q1, k1.t()) * 20.0).float()
            loss = 0.5 * (F.cross_entropy(logits, diag) + F.cross_entropy(logits.t(), diag))
            loss.backward()
            return loss
        try:
            l_pt = float(pt_nce().item())
            mb_pt = torch.cuda.max_memory_allocated(dev) / 1e6
            ms_pt = _bench_ms(pt_nce, warmup=2, iters=6)
            pt_str = f"{ms_pt:7.2f} ms | {mb_pt:5.0f} MB"
        except torch.OutOfMemoryError:
            ms_pt, mb_pt = float("nan"), float("nan")
            pt_str = "OOM (>12 GB)      "
            torch.cuda.empty_cache()

        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        def fb_nce():
            q1, k1 = q.detach().requires_grad_(True), k.detach().requires_grad_(True)
            loss = flashback.infonce(q1, k1, temperature=0.05, symmetric=True, alpha=8.0, pi_min=0.02)
            loss.backward()
            return loss
        l_fb = float(fb_nce().item())
        mb_fb = torch.cuda.max_memory_allocated(dev) / 1e6
        ms_fb = _bench_ms(fb_nce, warmup=3, iters=8)
        spd = f"{ms_pt/ms_fb:4.2f}x" if not np.isnan(ms_pt) else "no-OOM"
        vram_r = f"{mb_pt/mb_fb:5.1f}x less" if not np.isnan(mb_pt) else "fits 12GB"
        print(f"  N=M={N:5d} | PyTorch: {pt_str:20s} | Flashback: {ms_fb:7.2f} ms ({spd}) | {mb_fb:4.0f} MB ({vram_r})")


def bench_dit_and_retrieve():
    dev = torch.device("cuda:0")
    print("\n=== 3. Non-Causal Bidirectional Attention (Video DiT-style locally-peaked, H=16, D=128, BF16) ===")
    for T in [4096, 8192, 12288]:
        B, H, D = 1, 16, 128
        torch.manual_seed(7)
        # Locally coherent spatiotemporal patch embeddings (q.k / sqrt(128) ~ 11 inside matched patch -> sharp softmax)
        nb = T // 64
        patch_dirs = F.normalize(torch.randn(B, H, nb, 1, D, device=dev, dtype=torch.float32), dim=-1)
        q = (patch_dirs * 11.0 + 0.6 * torch.randn(B, H, nb, 64, D, device=dev)).reshape(B, H, T, D).to(torch.bfloat16).contiguous()
        k = (patch_dirs * 11.0 + 0.6 * torch.randn(B, H, nb, 64, D, device=dev)).reshape(B, H, T, D).to(torch.bfloat16).contiguous()
        v = torch.randn(B, H, T, D, device=dev, dtype=torch.bfloat16).contiguous()
        do = torch.randn_like(q)

        def sdpa_fn():
            q1, k1, v1 = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
            F.scaled_dot_product_attention(q1, k1, v1, is_causal=False).backward(do)

        def ex_fn():
            q1, k1, v1 = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
            flashback.attention(q1, k1, v1, is_causal=False, mode="exact_fwd", alpha=8.0, pi_min=0.02).backward(do)

        def sp_fn():
            q1, k1, v1 = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
            flashback.attention(q1, k1, v1, is_causal=False, mode="sparse_fwd", tau=0.95, m_cold=2).backward(do)

        ms_s = _bench_ms(sdpa_fn, warmup=3, iters=8)
        ms_e = _bench_ms(ex_fn, warmup=3, iters=8)
        ms_p = _bench_ms(sp_fn, warmup=3, iters=8)
        print(f"  T={T:5d} | FA2: {ms_s:6.2f} ms | exact_fwd: {ms_e:6.2f} ms ({ms_s/ms_e:4.2f}x) | sparse_fwd: {ms_p:6.2f} ms ({ms_s/ms_p:4.2f}x)")

    print("\n=== 4. flashback.retrieve (Differentiable Memory Retrieval, T_q=2048, H=8, D=128, BF16) ===")
    for M in [32768, 65536]:
        B, H, Tq, D = 1, 8, 2048, 128
        torch.manual_seed(9)
        nb_m = M // 64
        # Realistic clustered memory bank (queries retrieve sharp target slots: q.k / sqrt(128) ~ 12)
        slot_dirs = F.normalize(torch.randn(H, nb_m, 1, D, device=dev, dtype=torch.float32), dim=-1)
        keys = (slot_dirs * 11.5 + 0.6 * torch.randn(H, nb_m, 64, D, device=dev)).reshape(H, M, D).to(torch.bfloat16).contiguous()
        vals = torch.randn(H, M, D, device=dev, dtype=torch.bfloat16).contiguous()
        nb_q = Tq // 64
        pick = torch.randint(0, nb_m, (H, nb_q), device=dev)
        q_dirs = torch.gather(slot_dirs.squeeze(2), 1, pick.unsqueeze(-1).expand(H, nb_q, D)).unsqueeze(2)
        queries = (q_dirs * 11.5 + 0.6 * torch.randn(H, nb_q, 64, D, device=dev)).reshape(B, H, Tq, D).to(torch.bfloat16).contiguous()
        do = torch.randn_like(queries)

        def sdpa_ret():
            q1, k1, v1 = queries.detach().requires_grad_(True), keys.detach().requires_grad_(True), vals.detach().requires_grad_(True)
            F.scaled_dot_product_attention(q1, k1.unsqueeze(0), v1.unsqueeze(0), is_causal=False).backward(do)

        def ex_ret():
            q1, k1, v1 = queries.detach().requires_grad_(True), keys.detach().requires_grad_(True), vals.detach().requires_grad_(True)
            flashback.retrieve(q1, k1, v1, mode="exact_fwd", alpha=8.0, pi_min=0.02).backward(do)

        def sp_ret():
            q1, k1, v1 = queries.detach().requires_grad_(True), keys.detach().requires_grad_(True), vals.detach().requires_grad_(True)
            flashback.retrieve(q1, k1, v1, mode="sparse_fwd", tau=0.95, m_cold=2).backward(do)

        ms_s = _bench_ms(sdpa_ret, warmup=2, iters=6)
        ms_e = _bench_ms(ex_ret, warmup=2, iters=6)
        ms_p = _bench_ms(sp_ret, warmup=2, iters=6)
        print(f"  M={M:5d} slots | FA2: {ms_s:6.2f} ms | exact_fwd: {ms_e:6.2f} ms ({ms_s/ms_e:4.2f}x) | sparse_fwd: {ms_p:6.2f} ms ({ms_s/ms_p:4.2f}x)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=os.environ.get("FLASHBACK_DATA_DIR"))
    args = ap.parse_args()
    bench_kl_div(args.data_dir)
    bench_infonce()
    bench_dit_and_retrieve()
