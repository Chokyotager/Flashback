"""3-seed convergence benchmark on 28-layer Qwen3-0.6B (seq=4096, C4 tokens).

Compares on identical per-seed C4 token streams, AdamW schedule, and exact held-out C4 val loss:
  1. Exact SDPA (FA2) + Exact Chunked CE
  2. Flashback exact_fwd + Flashback ExHT CE (strictly 0.0000 bias full stack)
  3. Flashback sparse_fwd HT (tau=0.95+2) + Flashback ExHT CE
  4. Flashback sparse_fwd trunc (tau=0.95, no HT) + Flashback ExHT CE

Saves per-seed and aggregated mean/min/max traces to `runs/qwen_convergence.json`.
"""
from __future__ import annotations

import argparse
import json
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
def eval_exact_val(model, val_chunks: list[torch.Tensor]) -> float:
    """Evaluate exact held-out validation loss using exact SDPA and exact chunked CE."""
    was_train = model.training
    model.eval()
    total_loss = 0.0
    for val_ids in val_chunks:
        h = model.model(input_ids=val_ids[:, :-1]).last_hidden_state[0]
        loss = flashback.cross_entropy(h, model.lm_head.weight, val_ids[0, 1:], chunk_size=1024)
        total_loss += float(loss.item())
    if was_train:
        model.train()
    return total_loss / len(val_chunks)


def run_single_seed(
    model,
    base_state: dict,
    train_arr: np.ndarray,
    val_chunks: list[torch.Tensor],
    attn_kw: dict | None,
    use_exht_ce: bool,
    seed: int,
    seed_idx: int,
    steps: int,
    accum: int,
    eval_every: int,
    seq_len: int,
    lr: float,
    val0: float,
) -> dict:
    dev = torch.device("cuda:0")
    model.load_state_dict(base_state)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    orig = patch_qwen_attn(model, attn_kw)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Distinct C4 token slice per seed so Exact baseline also has realistic multi-seed spread
    base_off = seed_idx * (steps * accum + 4) * (seq_len + 1)

    trace = [{"step": 0, "val_loss": val0}]
    t0 = time.perf_counter()
    try:
        seq_cursor = 0
        for st in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                off = base_off + seq_cursor * (seq_len + 1)
                seq_cursor += 1
                ids = torch.from_numpy(np.array(train_arr[off : off + seq_len + 1], dtype=np.int64)).to(dev).unsqueeze(0)
                h = model.model(input_ids=ids[:, :-1]).last_hidden_state[0]
                if use_exht_ce:
                    loss = flashback.cross_entropy(h, model.lm_head.weight, ids[0, 1:], chunk_size=1024, alpha=16.0, beta=1.0, pi_min=1.0 / 512.0) / accum
                else:
                    loss = flashback.cross_entropy(h, model.lm_head.weight, ids[0, 1:], chunk_size=1024, pi_min=1.0) / accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if st % eval_every == 0 or st == steps:
                # Temporarily unpatch & disable checkpointing for exact held-out val eval
                unpatch(orig)
                model.gradient_checkpointing_disable()
                vl = eval_exact_val(model, val_chunks)
                trace.append({"step": st, "val_loss": vl})
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                orig = patch_qwen_attn(model, attn_kw)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    finally:
        unpatch(orig)
        model.gradient_checkpointing_disable()

    return {"seed": seed, "elapsed_s": elapsed, "trace": trace}


def aggregate_runs(runs: list[dict]) -> dict:
    steps = [p["step"] for p in runs[0]["trace"]]
    agg_trace = []
    for i, st in enumerate(steps):
        vals = [r["trace"][i]["val_loss"] for r in runs]
        agg_trace.append({
            "step": st,
            "val_loss": float(np.mean(vals)),
            "val_loss_min": float(np.min(vals)),
            "val_loss_max": float(np.max(vals)),
        })
    return {
        "final_mean": agg_trace[-1]["val_loss"],
        "final_min": agg_trace[-1]["val_loss_min"],
        "final_max": agg_trace[-1]["val_loss_max"],
        "elapsed_mean_s": float(np.mean([r["elapsed_s"] for r in runs])),
        "trace": agg_trace,
        "seeds": runs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=os.environ.get("FLASHBACK_DATA_DIR"))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out", type=str, default="runs/qwen_convergence.json")
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    n_seeds = len(args.seeds)
    train_needed = n_seeds * (args.steps * args.accum + 4) * (args.seq_len + 1)
    val_needed = 4 * (args.seq_len + 1) + 8192
    train_arr = _load_split_tokens(args.data_dir, "train", min_tokens=train_needed)
    val_arr = _load_split_tokens(args.data_dir, "validation", min_tokens=val_needed)

    # 3 held-out 4096-token C4 val windows (12,288 val tokens) for low-noise exact validation
    val_chunks = [
        torch.from_numpy(np.array(val_arr[8192 + k * (args.seq_len + 1) : 8192 + (k + 1) * (args.seq_len + 1)], dtype=np.int64)).to(dev).unsqueeze(0)
        for k in range(3)
    ]

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to(dev)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    val0 = eval_exact_val(model, val_chunks)
    print(f"=== {n_seeds}-Seed Qwen3-0.6B Convergence (seq={args.seq_len}, {args.steps} steps x accum={args.accum}, lr={args.lr}) ===", flush=True)
    print(f"Step-0 Exact Val Loss (12.3k C4 val tokens): {val0:.5f} (PPL {math.exp(val0):.3f})\n", flush=True)

    methods = [
        ("exact", "Exact SDPA + Exact CE", None, False),
        ("exact_fwd", "Flashback exact_fwd + ExHT CE", dict(mode="exact_fwd", alpha=24.0, pi_min=0.02), True),
        ("sparse_ht", "Flashback sparse_fwd HT (tau=0.95) + ExHT", dict(mode="sparse_fwd", tau=0.95, m_cold=2, use_ht_fwd=True), True),
        ("sparse_trunc", "Flashback sparse_fwd trunc (tau=0.95)", dict(mode="sparse_fwd", tau=0.95, m_cold=0, use_ht_fwd=False), False),
    ]

    results = {
        "model": "Qwen/Qwen3-0.6B",
        "gpu": torch.cuda.get_device_name(0),
        "seq_len": args.seq_len,
        "steps": args.steps,
        "accum": args.accum,
        "eval_every": args.eval_every,
        "lr": args.lr,
        "seeds": args.seeds,
        "val0": val0,
        "methods": {},
    }

    for key, label, attn_kw, use_exht in methods:
        runs = []
        for s_idx, seed in enumerate(args.seeds):
            r = run_single_seed(
                model, base_state, train_arr, val_chunks, attn_kw, use_exht,
                seed=seed, seed_idx=s_idx, steps=args.steps, accum=args.accum, eval_every=args.eval_every,
                seq_len=args.seq_len, lr=args.lr, val0=val0,
            )
            runs.append(r)
            print(f"  [{key:12s}] seed={seed} | final val={r['trace'][-1]['val_loss']:.5f} | {r['elapsed_s']:.1f}s", flush=True)
        agg = aggregate_runs(runs)
        results["methods"][key] = {"label": label, **agg}
        print(
            f"=> {label:42s} | mean={agg['final_mean']:.5f} [{agg['final_min']:.5f}..{agg['final_max']:.5f}] "
            f"(PPL {math.exp(agg['final_mean']):.3f})\n",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved convergence results to {out_path}")


if __name__ == "__main__":
    main()
