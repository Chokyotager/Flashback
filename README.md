# Flashback

**Flashback** provides standalone Triton primitives that accelerate softmax-bottlenecked Transformer and retrieval operators — **Attention** (causal, bidirectional/DiT, cross-attention), **large-vocabulary Cross-Entropy**, **Distillation / RLHF KL-Divergence**, **InfoNCE / CLIP Contrastive Loss**, and **Differentiable Memory Retrieval** — using exact tiled forward passes and unbiased Horvitz–Thompson (HT) sparse backward passes.

- **Six drop-in primitives:** `flashback.attention`, `flashback.prefix_attention`, `flashback.cross_entropy`, `flashback.kl_div`, `flashback.infonce`, and `flashback.retrieve`.
- **Strictly unbiased by default (`0.0000` gradient bias):** Exact tiled forward yields the exact log-sum-exp denominator (`Lse`), making every backward gradient a plain linear sum that can be sparsely HT-sampled without Jensen or SNIS bias.
- **Optional long-context sparse forward (`mode="sparse_fwd"`):** Computes structural anchor blocks first in SRAM, then uses an `O(NB²)` joint-variance Gaussian cumulant screen against exact anchor mass to stop early and HT-sample the remaining cold tail — accelerating **both** forward and backward while cutting training drift `2.0×–2.4×` below deterministic top-`k` truncation.
- **Minimal dependencies:** Pure PyTorch + Triton (`BF16`, `FP16`, `FP32`), zero custom C++/CUDA builds, zero GPU→CPU synchronisation in Attention and InfoNCE.

---

## Quick Start

```python
import flashback

# 1. Attention — causal LLM, bidirectional Video DiT (is_causal=False), or cross-attention (T_q != T_kv)
out = flashback.attention(q, k, v, is_causal=True, mode="exact_fwd")
out_sp = flashback.attention(q, k, v, is_causal=True, mode="sparse_fwd", tau=0.95, m_cold=2)

# 2. Shared-Prefix Group Attention for GRPO / Dr. GRPO (`G` completions sharing one `P`-token prompt)
o_pre, o_comp = flashback.prefix_attention(q_pre, k_pre, v_pre, q_comp, k_comp, v_comp, mode="exact_fwd")

# 3. Fused LM-Head + Cross-Entropy (ExHT)
loss_ce = flashback.cross_entropy(hidden, lm_head.weight, targets)

# 4. Fused LM-Head KL-Divergence (reverse=False: Distillation; reverse=True: RLHF / GRPO)
loss_kl = flashback.kl_div(h_student, w_student, h_teacher, w_teacher, reverse=True)

# 5. 2D Block-HT InfoNCE / CLIP Contrastive Loss (never materialises [N, M] logits)
loss_clip = flashback.infonce(img_emb, txt_emb, temperature=0.05, symmetric=True)

# 6. Differentiable Large-Memory Retrieval (live unbiased gradients to cold memory slots)
mem_out = flashback.retrieve(queries, mem_keys, mem_values, mode="exact_fwd")
```

---

## How It Works

Softmax concentrates almost all probability mass into a tiny active set (on `Qwen3-0.6B`, `~1.3%` of the `151,936`-token vocabulary holds `99.97%` of LM-head gradient energy, and a handful of `64×64` blocks hold `>90%` of attention mass).

1. **Exact forward (`exact_fwd`, `cross_entropy`, `kl_div`, `infonce`):** Putting a random sample inside a nonlinear division ($`1/Z`$) or logarithm ($`\log Z`$) introduces permanent Jensen bias. Running tiled FlashAttention-2 (or `T`-chunked LM-head / 2D-tiled InfoNCE) computes exact $`\mathrm{Lse}`$ without materialising `[T, T]`, `[T, V]`, or `[N, M]` tensors, while collecting a free per-block or per-vocab importance score in the same pass.
2. **Strictly unbiased sparse backward:** Once $`\mathrm{Lse}`$ is exact, all backward gradients ($`dQ, dK, dV, dH, dW`$) are purely linear sums. Continuous Optimal Horvitz–Thompson selection assigns $`\pi_i = \mathrm{clip}(\alpha \cdot s_i^\beta, \pi_{\min}, 1)`$, compacts active blocks on GPU, and weights kept terms by $`1/\pi_i`$. In Attention `dQ`, subtracting the head key mean ($`dQ \mathrel{-}= (\sum_j dS_{ij})\,\bar{K}`$) acts as a zero-cost, strictly unbiased control variate; in InfoNCE, positive pairs are computed exactly in $`O(N \cdot D)`$ and 2D Block-HT sparsifies only the negatives.
3. **Long-context sparse forward (`mode="sparse_fwd"`):** For Attention and Retrieval, Flashback visits structural anchor blocks (sink + local window for causal; local neighbourhood for bidirectional; top-1 centroid block for cross-attention/retrieval) first to obtain exact $`Z_{\text{struct}}`$ in SRAM, estimates distant block mass at $`O(N_B^2)`$ cost via a joint-variance Gaussian cumulant, pulls minimal exact hot blocks until mass reaches $`\tau`$, and HT-samples $`m_{\text{cold}}`$ cold blocks with logit offset $`\log(1/\pi_b)`$ so cold blocks keep receiving gradients during training.

<details>
<summary>Mathematical details &amp; theoretical notes</summary>

### 1. Strictly Unbiased Backward (`mode="exact_fwd"`, `cross_entropy`, `kl_div`, `infonce`)

Given exact $`\mathrm{Lse}`$ from forward, every probability $`p_{ij} = \exp(z_{ij} - \mathrm{Lse}_i)`$ is exact and enters every backward contraction linearly. With independent Bernoulli indicators $`z_b \sim \mathrm{Bernoulli}(\pi_b)`$ determined solely by forward scores and linear HT weights $`w_b = z_b / \pi_b`$:

<p align="center">

$`\displaystyle \mathbb{E}[w_b] = 1 \implies \mathbb{E}[\widehat{dQ}] = dQ,\quad \mathbb{E}[\widehat{dK}] = dK,\quad \mathbb{E}[\widehat{dV}] = dV,\quad \mathbb{E}[\widehat{dH}] = dH,\quad \mathbb{E}[\widehat{dW}] = dW`$

</p>

For **Forward KL** ($`\mathrm{KL}(p_t \Vert p_s)`$) and **Reverse KL** ($`\mathrm{KL}(p_s \Vert p_t)`$), exact chunked forward supplies exact $`\mathrm{Lse}_s, \mathrm{Lse}_t, \ell_i`$, so both logit gradients enter HT linearly:

<p align="center">

$`\displaystyle \widehat{dP}^{\text{fwd}}_{ij} = \frac{w_j}{T_{\text{temp}}}(p_{s,ij} - p_{t,ij}), \qquad \widehat{dP}^{\text{rev}}_{ij} = \frac{w_j}{T_{\text{temp}}}\,p_{s,ij}\!\left(\log p_{s,ij} - \log p_{t,ij} - \ell_i\right)`$

</p>

For **Attention `dQ`**, because $`\sum_j dS_{ij} = \sum_j P_{ij}(dP_{ij} - D_i) \equiv 0`$ identically, subtracting the head key mean $`\bar{K}`$ preserves exact unbiasedness while cancelling common-mode variance:

<p align="center">

$`\displaystyle \mathbb{E}\!\left[\sum_j w_j\, dS_{ij}\,(K_j - \bar{K})\right] = dQ_i - \bar{K}\underbrace{\sum_j dS_{ij}}_{= 0} = dQ_i`$

</p>

### 2. Online $`Z_{\text{struct}}`$ + Cumulant Sparse Forward (`mode="sparse_fwd"`)

For each query block $`q_b`$ and distant key block $`k_b`$, the joint-variance Gaussian cumulant estimates the distant-to-anchor partition ratio at $`O(N_B^2)`$ cost using block means $`\bar{q}, \bar{k}`$ and second moments $`\mathbb{E}[q^2], \mathbb{E}[k^2]`$:

<p align="center">

$`\displaystyle \widehat{\mathrm{Var}}_{i \in q_b,\, j \in k_b}(q_i \cdot k_j) = \mathbb{E}[q^2]\cdot\mathbb{E}[k^2] - \bar{q}^2\cdot\bar{k}^2, \qquad \frac{\widehat{Z}_{k_b}}{Z_{\text{struct}}} = B \exp\!\left(\bar{q}\cdot\bar{k} + \tfrac{1}{2}\widehat{\mathrm{Var}} - \mathrm{Lse}_{\text{struct}}\right)`$

</p>

When exact hot blocks lock down $`1 - \epsilon \ge \tau`$ of softmax mass, adding $`\log(1/\pi_b)`$ on HT-sampled cold blocks cancels first-order truncation bias $`O(\epsilon)`$, leaving only second-order SNIS bias $`O(v_c \epsilon^2)`$ while preserving gradient flow to cold blocks.

</details>

---

## Benchmarks (RTX 4070 `sm_89`, BF16)

### Causal Attention — Real `Qwen3-0.6B` C4 Activations (`Hq=16, Hkv=8, D=128`)

| SeqLen | FA2 Total | `exact_fwd` Total *(0 bias)* | `sparse_fwd` Total *(`τ=0.95+2` HT)* | FA2 Bwd | `exact_fwd` Bwd |
|---:|---:|---:|---:|---:|---:|
| `2,048` | `1.45 ms` | **`1.31 ms` (`1.11×`)** | `1.73 ms` (`0.84×`) | `1.10 ms` | **`0.90 ms` (`1.21×`)** |
| `4,096` | `5.05 ms` | **`3.33 ms` (`1.52×`)** | **`3.54 ms` (`1.43×`)** | `3.76 ms` | **`1.84 ms` (`2.04×`)** |
| `8,192` | `17.13 ms` | **`9.15 ms` (`1.87×`)** | **`8.56 ms` (`2.00×`)** | `13.03 ms` | **`3.87 ms` (`3.36×`)** |
| `12,288` | `37.35 ms` | **`18.29 ms` (`2.04×`)** | **`15.59 ms` (`2.40×`)** | `26.97 ms` | **`6.28 ms` (`4.30×`)** |

### Vocabulary Losses (`V=151,936, T=2048, D=1024`, Real `Qwen3-0.6B` LM-Head) & Contrastive / Retrieval

| Primitive & Workload | PyTorch Baseline | Flashback | Speedup | Peak VRAM |
|---|---:|---:|---:|---:|
| **`cross_entropy`** (`V=152k, T=2048`) | `60.95 ms` (`5,668 MB`) | **`15.72 ms`** (`2,321 MB`) | **`3.88×`** | **`2.4×` less** |
| **`kl_div` Forward** (Distillation, `V=152k`) | `117.52 ms` (`9,351 MB`) | **`52.45 ms`** (`1,262 MB`) | **`2.24×`** | **`7.4×` less** |
| **`kl_div` Reverse** (RLHF/GRPO, `V=152k`) | `132.87 ms` (`10,596 MB`) | **`35.04 ms`** (`1,262 MB`) | **`3.79×`** | **`8.4×` less** |
| **`infonce`** (Symmetric CLIP, `N=16,384, D=512`) | `72.46 ms` (`5,436 MB`) | **`64.16 ms`** (`219 MB`) | **`1.13×`** | **`24.8×` less** |
| **`infonce`** (Symmetric CLIP, `N=32,768, D=512`) | OOM (`>12 GB`) | **`159.47 ms`** (`439 MB`) | **no-OOM** | **fits 12 GB** |
| **`attention(is_causal=False)`** (DiT-style, `T=12,288`) | `72.87 ms` (FA2) | `33.41 ms` (`exact`) / **`7.30 ms`** (`sparse`) | **`2.18×` / `9.98×`** | — |
| **`prefix_attention`** (GRPO/Dr. GRPO, `G=16, P=8192, C=1024`) | `348.01 ms` (`7,535 MB`) | `51.68 ms` (`exact`) / **`32.58 ms`** (`sparse`) | **`6.73×` / `10.68×`** | **`6.0×` less** |
| **`retrieve`** (`M=65,536` slots, `T_q=2,048`) | `33.19 ms` (FA2) | `17.01 ms` (`exact`) / **`5.27 ms`** (`sparse`) | **`1.95×` / `6.30×`** | — |

### Training Parity: 30-Step `Qwen3-0.6B` Finetuning (`seq=4096`, `122.9k` C4 Tokens, Held-Out Exact Val)

| Attention Method | Exact Val Loss | ΔVal vs. Exact | Exact Val PPL |
|---|---:|---:|---:|
| Exact SDPA (FA2) | `2.94708` | `0.00000` | `19.050` |
| **Flashback `exact_fwd`** (`α=8, π_min=0.02`) | **`2.94984`** | **`+0.00276`** | **`19.103`** |
| **Flashback `sparse_fwd` HT** (`τ=0.95 + 2`) | **`2.94928`** | **`+0.00220`** | **`19.092`** |
| Flashback `sparse_fwd` `trunc` (`τ=0.95`, no HT) | `2.95238` | `+0.00530` | `19.151` |
| **Flashback `sparse_fwd` HT** (`τ=0.90 + 2`) | **`2.95243`** | **`+0.00535`** | **`19.152`** |
| Flashback `sparse_fwd` `trunc` (`τ=0.90`, no HT) | `2.95803` | `+0.01095` | `19.260` |

*Step-0 exact validation loss: `3.23009` (PPL `25.282`). HT cold-tail sampling cuts training drift by `2.0×–2.4×` relative to deterministic top-`k` truncation at the same threshold.*

---

## Reproducing

```bash
pip install -e .
python tests/test_flashback.py
python benchmarks/bench_flashback.py
python benchmarks/bench_primitives.py
python benchmarks/qwen_train_compare.py
```

---

## Citation & Licence

If you use this software, please cite it via [CITATION.cff](CITATION.cff). Released under the [MIT Licence](LICENSE).
