"""Compare Attention modes in 30-step Qwen3-0.6B training on real C4 tokens (seq=4096):
  1. Exact PyTorch SDPA (FlashAttention-2)
  2. Flashback exact_fwd (Exact Fwd + Strictly Unbiased Block-HT Bwd)
  3. Flashback sparse_fwd HT (Z_struct + Cumulant + HT cold, tau=0.90 & 0.95)
  4. Flashback sparse_fwd trunc (Z_struct + Cumulant deterministic trunc, tau=0.90 & 0.95)

All 4 runs use identical init weights, C4 token stream, AdamW schedule, and exact chunked
cross-entropy, and evaluate held-out EXACT SDPA validation loss on C4 val!
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flashback


def _load_split_tokens(data_dir: str | None, split: str, min_tokens: int) -> np.ndarray:
    fname = "c4_qwen_train.bin" if split == "train" else "c4_qwen_val.bin"
    if data_dir:
        p = Path(data_dir) / fname
        if p.exists():
            return np.memmap(p, dtype=np.int32, mode="r")
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    ds = load_dataset("allenai/c4", "en", split=split, streaming=True)
    ids: list[int] = []
    for row in ds:
        ids.extend(tok.encode(row["text"], add_special_tokens=False))
        if len(ids) >= min_tokens:
            break
    return np.asarray(ids[:min_tokens], dtype=np.int32)


def patch_qwen_attn(model, attn_kw: dict | None):
    orig = []
    if attn_kw is None:
        return orig
    for layer in model.model.layers:
        attn = layer.self_attn
        orig.append((attn, attn.forward))

        def make_fwd(m, kw):
            def cf(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, cache_position=None, **kwargs):
                ish = hidden_states.shape[:-1]
                hsh = (*ish, -1, m.head_dim)
                q = m.q_norm(m.q_proj(hidden_states).view(hsh)).transpose(1, 2)
                k = m.k_norm(m.k_proj(hidden_states).view(hsh)).transpose(1, 2)
                v = m.v_proj(hidden_states).view(hsh).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                o = flashback.attention(q, k, v, **kw)
                o = o.transpose(1, 2).reshape(*ish, -1).contiguous()
                return m.o_proj(o), None
            return cf

        attn.forward = make_fwd(attn, attn_kw)
    return orig


def unpatch(orig):
    for attn, fn in orig:
        attn.forward = fn


@torch.no_grad()
def eval_exact_val(model, val_ids: torch.Tensor, chunk_size: int = 1024) -> float:
    """Evaluate exact held-out validation loss using exact SDPA and exact chunked CE."""
    model.eval()
    h = model.model(input_ids=val_ids[:, :-1]).last_hidden_state[0]
    w = model.lm_head.weight
    tgts = val_ids[0, 1:]
    # Exact loss (no grad needed)
    loss = flashback.cross_entropy(h, w, tgts, chunk_size=chunk_size)
    return float(loss.item())


def run_train(
    name: str,
    base_state: dict,
    model,
    train_arr: np.memmap,
    val_ids: torch.Tensor,
    attn_kw: dict | None,
    steps: int = 30,
    seq_len: int = 4096,
    lr: float = 2e-5,
):
    dev = torch.device("cuda:0")
    model.load_state_dict(base_state)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    orig = patch_qwen_attn(model, attn_kw)

    torch.manual_seed(42)
    t0 = time.perf_counter()
    train_losses = []
    try:
        for st in range(steps):
            off = st * (seq_len + 1)
            ids = torch.from_numpy(np.array(train_arr[off : off + seq_len + 1], dtype=np.int64)).to(dev).unsqueeze(0)
            opt.zero_grad(set_to_none=True)
            h = model.model(input_ids=ids[:, :-1]).last_hidden_state[0]
            # Use exact chunked CE (pi_min=1.0 -> exact dH/dW) so ONLY Attention differs across runs!
            loss = flashback.cross_entropy(h, model.lm_head.weight, ids[0, 1:], chunk_size=1024, pi_min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(float(loss.item()))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    finally:
        unpatch(orig)

    model.gradient_checkpointing_disable()
    val_loss = eval_exact_val(model, val_ids)
    print(
        f"{name:36s} | Exact Val Loss = {val_loss:.5f} (PPL {math.exp(val_loss):6.3f}) | "
        f"Mean Train = {np.mean(train_losses[-5:]):.4f} | Time = {elapsed:5.1f}s ({elapsed/steps*1000:.0f} ms/st)",
        flush=True,
    )
    return val_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=os.environ.get("FLASHBACK_DATA_DIR"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seq-len", type=int, default=4096)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    seq_len = args.seq_len
    steps = args.steps
    train_arr = _load_split_tokens(args.data_dir, "train", min_tokens=steps * (seq_len + 1))
    val_arr = _load_split_tokens(args.data_dir, "validation", min_tokens=8192 + seq_len + 1)
    val_ids = torch.from_numpy(np.array(val_arr[8192 : 8192 + seq_len + 1], dtype=np.int64)).to(dev).unsqueeze(0)

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to(dev)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    v0 = eval_exact_val(model, val_ids)
    print(f"=== {steps}-Step Qwen3-0.6B Training Comparison (seq={seq_len}, {steps*seq_len/1e3:.1f}k C4 tokens, AdamW lr=2e-5) ===")
    print(f"Step-0 Exact Val Loss = {v0:.5f} (PPL {math.exp(v0):.3f})\n", flush=True)

    run_train("1. Exact SDPA (FA2 baseline)", base_state, model, train_arr, val_ids, None, steps=steps, seq_len=seq_len)
    run_train("2. Flashback exact_fwd (a=8, pm=.02)", base_state, model, train_arr, val_ids, dict(mode="exact_fwd", alpha=8.0, pi_min=0.02), steps=steps, seq_len=seq_len)
    run_train("3. Flashback sp_fwd HT    (tau=0.95)", base_state, model, train_arr, val_ids, dict(mode="sparse_fwd", tau=0.95, m_cold=2, use_ht_fwd=True), steps=steps, seq_len=seq_len)
    run_train("4. Flashback sp_fwd trunc (tau=0.95)", base_state, model, train_arr, val_ids, dict(mode="sparse_fwd", tau=0.95, m_cold=0, use_ht_fwd=False), steps=steps, seq_len=seq_len)
    run_train("5. Flashback sp_fwd HT    (tau=0.90)", base_state, model, train_arr, val_ids, dict(mode="sparse_fwd", tau=0.90, m_cold=2, use_ht_fwd=True), steps=steps, seq_len=seq_len)
    run_train("6. Flashback sp_fwd trunc (tau=0.90)", base_state, model, train_arr, val_ids, dict(mode="sparse_fwd", tau=0.90, m_cold=0, use_ht_fwd=False), steps=steps, seq_len=seq_len)


if __name__ == "__main__":
    main()
