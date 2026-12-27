# Flashback

**Flashback** provides standalone Triton primitives for softmax-bottlenecked Transformer and retrieval operators — **Attention**, **Shared-Prefix Group Attention**, **Cross-Entropy**, **KL-Divergence**, **InfoNCE**, and **Differentiable Memory Retrieval** — using exact tiled forward passes and unbiased Horvitz–Thompson (HT) sparse backward passes.

- **Strictly unbiased by default (`0.0000` gradient bias):** Exact tiled forward computes the exact log-sum-exp denominator (`Lse`) without materialising `[T, T]`, `[T, V]`, or `[N, M]` matrices, turning every backward gradient into a plain linear sum that can be sparsely HT-sampled with zero Jensen or SNIS bias.
- **Optional long-context sparse forward (`mode="sparse_fwd"`):** Visits structural anchor blocks first in SRAM, screens distant blocks at `O(NB²)` cost via a joint-variance Gaussian cumulant against exact anchor mass, and HT-samples the cold tail — speeding up **both** forward and backward while beating deterministic top-`k` truncation across every seed.
- **Six drop-in primitives, minimal dependencies:** `attention`, `prefix_attention`, `cross_entropy`, `kl_div`, `infonce`, and `retrieve` in pure PyTorch + Triton (`BF16`, `FP16`, `FP32`, GQA, zero C++/CUDA builds).

![Flashback Benchmarks](docs/flashback_benchmarks.svg)

---

## Quick Start

```bash
pip install flashback-torch
```

```python
import flashback

# Causal LLM, bidirectional Video DiT (is_causal=False), or cross-attention (T_q != T_kv)
out = flashback.attention(q, k, v, is_causal=True, mode="exact_fwd")
out_sp = flashback.attention(q, k, v, is_causal=True, mode="sparse_fwd", tau=0.95, m_cold=2)

# Shared-prefix group attention for GRPO / Dr. GRPO (`G` completions sharing one `P`-token prompt)
o_pre, o_comp = flashback.prefix_attention(q_pre, k_pre, v_pre, q_comp, k_comp, v_comp)

# Fused LM-head losses (exact chunked forward + unbiased OptHT sparse backward)
loss_ce = flashback.cross_entropy(hidden, lm_head.weight, targets)
loss_kl = flashback.kl_div(h_s, w_s, h_t, w_t, reverse=True)  # reverse=False for distillation

# 2D Block-HT InfoNCE / CLIP (never materialises [N, M]) & differentiable memory retrieval
loss_clip = flashback.infonce(img_emb, txt_emb, temperature=0.05, symmetric=True)
mem_out = flashback.retrieve(queries, mem_keys, mem_values)
```

---

## How It Works

Softmax concentrates almost all probability mass into a tiny active set (on `Qwen3-0.6B`, `~1.3%` of the `151,936`-token vocabulary holds `99.97%` of LM-head gradient energy, and a handful of `64×64` blocks hold `>90%` of attention mass).

1. **Keep forward exact (`exact_fwd`, `cross_entropy`, `kl_div`, `infonce`).** Putting a random sample inside a nonlinear division (`1 / Z`) or logarithm (`log Z`) creates permanent Jensen bias. Tiled exact forward gives exact `Lse` with low VRAM while collecting a free per-block or per-vocab importance score in the same pass.
2. **Sparsify the linear backward pass without bias.** Once `Lse` is exact, every backward contraction (`dQ, dK, dV, dH, dW`) is a plain linear sum. Continuous Optimal Horvitz–Thompson selection assigns `π_i = clip(α · s_i^β, π_min, 1)`, compacts active blocks on GPU, and weights kept terms by `1 / π_i`. Attention `dQ` adds a zero-cost unbiased key-centroid control variate (`dQ -= (∑ dS) · K̄`), and `infonce` computes positive pairs exactly in `O(N·D)` while sparsifying only negatives.
3. **Optional online sparse forward (`mode="sparse_fwd"`).** For long-context Attention, `prefix_attention`, and `retrieve`, Flashback computes structural anchor blocks first in SRAM, estimates distant block mass at `O(NB²)` cost via a joint-variance Gaussian cumulant, keeps exact hot blocks until mass reaches `τ` (leaving diffuse heads dense automatically), and HT-samples `m_cold` cold blocks with logit offset `log(1 / π_b)` so cold blocks keep receiving gradients.

<details>
<summary>Mathematical details &amp; theoretical notes</summary>

For exact forward (`mode="exact_fwd"`, `cross_entropy`, `kl_div`, `infonce`), every probability $`p_{ij} = \exp(z_{ij} - \mathrm{Lse}_i)`$ is exact. With independent Bernoulli inclusion indicators $`z_b \sim \mathrm{Bernoulli}(\pi_b)`$ determined solely by forward scores and linear HT weights $`w_b = z_b / \pi_b`$:

<p align="center">

$`\displaystyle \mathbb{E}[w_b] = 1 \implies \mathbb{E}[\widehat{dQ}] = dQ,\quad \mathbb{E}[\widehat{dK}] = dK,\quad \mathbb{E}[\widehat{dV}] = dV,\quad \mathbb{E}[\widehat{dH}] = dH,\quad \mathbb{E}[\widehat{dW}] = dW`$

</p>

For **Forward KL** ($`\mathrm{KL}(p_t \Vert p_s)`$) and **Reverse KL** ($`\mathrm{KL}(p_s \Vert p_t)`$), exact chunked forward supplies exact $`\mathrm{Lse}_s, \mathrm{Lse}_t, \ell_i`$, so both logit gradients enter HT linearly:

<p align="center">

$`\displaystyle \widehat{dP}^{\text{fwd}}_{ij} = \frac{w_j}{T_{\text{temp}}}(p_{s,ij} - p_{t,ij}), \qquad \widehat{dP}^{\text{rev}}_{ij} = \frac{w_j}{T_{\text{temp}}}\,p_{s,ij}\!\left(\log p_{s,ij} - \log p_{t,ij} - \ell_i\right)`$

</p>

In **Attention `dQ`**, because $`\sum_j dS_{ij} = \sum_j P_{ij}(dP_{ij} - D_i) \equiv 0`$ identically, subtracting the head key mean $`\bar{K}`$ preserves exact unbiasedness while cancelling common-mode variance:

<p align="center">

$`\displaystyle \mathbb{E}\!\left[\sum_j w_j\, dS_{ij}\,(K_j - \bar{K})\right] = dQ_i - \bar{K}\underbrace{\sum_j dS_{ij}}_{= 0} = dQ_i`$

</p>

In **`mode="sparse_fwd"`**, the $`O(N_B^2)`$ joint-variance Gaussian cumulant estimates the distant-to-anchor partition ratio using block means $`\bar{q}, \bar{k}`$ and second moments $`\mathbb{E}[q^2], \mathbb{E}[k^2]`$:

<p align="center">

$`\displaystyle \widehat{\mathrm{Var}}_{i \in q_b,\, j \in k_b}(q_i \cdot k_j) = \mathbb{E}[q^2]\cdot\mathbb{E}[k^2] - \bar{q}^2\cdot\bar{k}^2, \qquad \frac{\widehat{Z}_{k_b}}{Z_{\text{struct}}} = B \exp\!\left(\bar{q}\cdot\bar{k} + \tfrac{1}{2}\widehat{\mathrm{Var}} - \mathrm{Lse}_{\text{struct}}\right)`$

</p>

When exact hot blocks capture $`1 - \epsilon \ge \tau`$ of softmax mass, adding $`\log(1/\pi_b)`$ on HT-sampled cold blocks cancels first-order truncation bias $`O(\epsilon)`$, leaving only second-order SNIS bias $`O(v_c \epsilon^2)`$.

</details>

---

## Benchmarks (RTX 4070 `sm_89`, BF16)

### 3-Seed Convergence: 28-Layer `Qwen3-0.6B` (`seq=4096`, 200 steps, C4, Held-Out Exact Val)

| Method (3 seeds `42, 43, 44`, `819k` tok/seed) | Exact Val Loss (min–max) | ΔVal vs. Exact | Val PPL | E2E Time |
| :--- | :---: | :---: | :---: | :---: |
| Exact SDPA + Exact CE | `2.9534` (`2.9529–2.9543`) | `0.0000` | `19.17` | `121.9 s` (`1.00×`) |
| **Flashback `exact_fwd` + `ExHT` CE** | **`2.9563`** (`2.9549–2.9573`) | **`+0.0029`** | `19.23` | **`112.0 s` (`1.09×`)** |
| **Flashback `sparse_fwd` HT + `ExHT` CE** | **`2.9550`** (`2.9547–2.9554`) | **`+0.0016`** | **`19.20`** | **`115.7 s` (`1.05×`)** |
| `sparse_fwd` `trunc` (no HT, Exact CE) | `2.9621` (`2.9620–2.9622`) | `+0.0087` | `19.34` | `125.2 s` (`0.97×`) |

*Step-0 exact validation loss (12.3k C4 val tokens): `3.2294` (PPL `25.26`). Over 200 steps (`2.46M` unique C4 tokens across 3 seeds), `sparse_fwd` HT + `ExHT` cut drift by **`5.4×`** compared to deterministic top-`k` truncation (`+0.0016` vs. `+0.0087` nats) while running `1.05×` faster E2E.*

### Primitive Speedups & Peak VRAM vs. PyTorch / FlashAttention-2

| Primitive & Workload | PyTorch / FA2 | Flashback (`exact_fwd` / `sparse_fwd`) | Speedup | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **`attention`** (Causal Qwen3 `12k`, `Hq=16, Hkv=8`) | `37.35 ms` | `18.29 ms` / **`15.59 ms`** (`6.28 ms` bwd) | **`2.04×` / `2.40×`** | — |
| **`attention`** (Bidirectional DiT `12k`, `H=16`) | `72.87 ms` | `33.41 ms` / **`7.30 ms`** | **`2.18×` / `9.98×`** | — |
| **`prefix_attention`** (GRPO `G=16, P=8k, C=1k`) | `348.01 ms` | `51.68 ms` / **`32.58 ms`** | **`6.73×` / `10.68×`** | **`6.0×` less** |
| **`retrieve`** (`65,536` memory slots, `T_q=2k`) | `33.19 ms` | `17.01 ms` / **`5.27 ms`** | **`1.95×` / `6.30×`** | — |
| **`cross_entropy`** (`V=151,936, T=2048`) | `60.95 ms` | **`15.72 ms`** | **`3.88×`** | **`2.4×` less** |
| **`kl_div`** (Forward Distill / Reverse RLHF `V=152k`) | `117.5` / `132.9 ms` | **`52.5 ms`** / **`35.0 ms`** | **`2.24×` / `3.79×`** | **`7.4×–8.4×` less** |
| **`infonce`** (Symmetric CLIP `16k`; `32k` avoids OOM) | `72.46 ms` / OOM | **`64.16 ms`** / **`159.5 ms`** | **`1.13×`** / **no-OOM** | **`24.8×` less** |

---

## Reproducing

```bash
pip install -e .
python tests/test_flashback.py
python benchmarks/bench_flashback.py
python benchmarks/bench_primitives.py
python benchmarks/qwen_train_compare.py --steps 200 --eval-every 25 --seeds 42 43 44
python benchmarks/plot_benchmarks.py
```

---

## Citation & Licence

If you use this software, please cite it via [CITATION.cff](CITATION.cff). Released under the [MIT Licence](LICENSE).
