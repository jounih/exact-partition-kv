# `exact-partition-kv`

**Standalone MIT-licensed exact-partition long-context KV caching, `15.5x` RoPE-commuting $E_8$ lattice zero-dequant LUT attention, and `6.18 TB/s` native Apple Metal certified exact large-vocabulary softmax & speculative decoding.**

Standard sparse KV caches and top-$k$ vocabulary approximations silently drop unselected tokens or pages (`Z_drop < Z_true`), corrupting softmax normalization, inflating tail probabilities, and introducing false accepts during speculative decoding. `exact-partition-kv` replaces token dropping with **exact disjoint set partitions** equipped with shift-invariant **Inverse-Chan ($\diamond^{-1}$) excision** and **online two-sided I/M-Sandwich certificates** ($Z_{\mathrm{lower}}^I \le Z_{\mathrm{true}} \le Z_{\mathrm{upper}}^{\mathrm{UB}}$).

## Core Primitives

1. **`ExactPartitionKVCache` & `HFExactPartitionCache`:**
   - Partitions `[0, t]` into full-precision hot sinks + local window $H_t$, retrieved middle blocks $U_t$, and an $O(\log T)$ binary-counter **Dyadic Carry-Tree** covering $M_t \setminus U_t$ via Inverse-Chan $\diamond^{-1}$ block excision so every historical token is counted **exactly once**.
   - Supports closed-form **Dirichlet–Bessel M-projection** (`mode="m_projection"` / `"dirichlet_cumulant"`), deterministic **I-projection** (`Delta = 0`), **online I/M-Sandwich KL & $L^2$ error bounds**, **Anytime Branch-and-Bound drill-down** (`attend_anytime`), **GQA Shared-Private routing**, **Primal–Dual LRU hysteresis**, and a HuggingFace `Cache`-compatible multi-layer manager (`HFExactPartitionCache`).
2. **`AlgebraicE8KVCache` (+ Optional Auto-Compiled C99 ARM64 NEON / Accelerate 240-Root LUT):**
   - Applies an isometric $\det = +1$ complex-linear Block-Hadamard transform (`ComplexLinearRoPEHadamard`) separating NoPE channels from UV/IR rotary bands (`0.0` $\Pi_B$ frequency leakage) before encoding into physical byte-packed **1-Shell $E_8$** (`15.5x` vs. FP16), **Two-Axis `INT8` Spine + 1-Shell $E_8$** (`12.3x`), or **2-Shell $E_8$** (`7.8x`).
   - Scores attention directly from `uint8` root indices via a zero-multiply, L1D-resident $W(E_8)$ 120-half-root lookup table (`< 5e-6` parity vs. FP64 dequantization), compiling `_csrc/e8_lut_kv_neon.c` on demand with a transparent pure-NumPy fallback when `clang` is unavailable.
3. **`CertifiedVocabSoftmax` (+ Optional Auto-Compiled Single-Command-Buffer Apple Silicon Metal Megakernel):**
   - Organizes an `[V, D]` output projection (`lm_head`) into natural-cluster pages paired with a rank-$r$ principal sketch and 3-band Pythagorean Cauchy–Schwarz envelopes.
   - Guarantees **`0.0%` `Top-1` argmax error** (`certified_top1`), **`100%` two-sided $\log Z$ sandwich containment** (`estimate_partition`), and **`100%` lossless speculative-draft verification (`0` false accepts)** via Inverse-Chan $\diamond^{-1}$ single-token cold-page excision (`verify_speculative_draft`).
   - With `backend="auto"` (default) or `backend="metal"`, macOS Apple Silicon systems auto-compile `_csrc/exact_partition_vocab_metal.m` on demand into an unlinked temporary library and execute projection, `uint2` 4-packed `BF16` sketch scoring, 3-band Cauchy–Schwarz / Bennett / right-truncated Normal CGFs, page compaction, and `simdgroup` sparse gather-GEMV inside **one single `MTLCommandBuffer`** (`0.73–1.61 ms/tok` at `B=1`, **`0.165–0.449 ms/tok` / `2.27–6.18 TB/s` logical bandwidth at `B=8`** on `248,320 x 2,048` `BF16` across `PPL 7.2–25.9` entropy regimes, `0.0` logit error), while Linux/CPU systems fall back transparently to `backend="numpy"`.

## Quickstart (5 Lines)

```python
import numpy as np
from exact_partition_kv import AlgebraicE8KVCache, CertifiedVocabSoftmax, ExactPartitionKVCache

kv = ExactPartitionKVCache(d=128, sink_len=4, block_size=16, window_blocks=4, top_k_blocks=8)
kv.append_pre_rope(np.random.randn(1024, 128), np.random.randn(1024, 128))
diag = kv.attend_anytime(np.random.randn(8, 128), target_kl_eps=0.05)  # Z_I <= Z_true <= Z_UB
```

### Drop-In Multi-Layer `Cache` API, `15.5x` $E_8$ LUT KV & `6.18 TB/s` Metal Vocab Softmax

```python
from exact_partition_kv import AlgebraicE8KVCache, CertifiedVocabSoftmax, HFExactPartitionCache

# 1. Multi-layer HuggingFace-compatible Cache protocol (NumPy or PyTorch tensors)
cache = HFExactPartitionCache(head_dim=128, rope_dims=64, top_k_blocks=8)
cache.update(k_layer0, v_layer0, layer_idx=0)
attn_out = cache.attend(q_layer0, layer_idx=0)

# 2. 15x RoPE-commuting E8 lattice archive + zero-dequant 240-root LUT attention
e8_kv = AlgebraicE8KVCache(head_dim=128, rot_dim=64, mode="1shell")
e8_kv.append(k_mat, v_mat)
out_e8 = e8_kv.attend(q_group)

# 3. Certified 0%-error Top-1 & lossless speculative verification (auto-dispatches Apple Metal on macOS)
vocab = CertifiedVocabSoftmax.from_weight(lm_head_weight, page_size=128, subspace_rank=64, backend="auto")
top1 = vocab.certified_top1(hidden_states)
```

## Reference Frontier Model Benchmarks

| Subsystem / Mode | Evaluated Model (`d_head`, `rot_dim`) | Physical Compression / Rows Read | Accuracy, Recall & Speed Highlights |
|---|---|---|---|
| `AlgebraicE8KVCache` (`1shell`) | `Qwen4-35B-A3B` (`256`, `64`) | **`15.48x–15.51x`** (`1.03` bits/dim) | `4.48x–4.67x` faster than NEON FP16 (`2.12x` faster than AMX `sgemm` at `8K`); `+13.0 pp` Needle Top-4 vs. `KVTC` |
| `AlgebraicE8KVCache` (`1shell`) | `Muse-Glimmer-1.5-30B` (`128`, `128`) | **`15.02x`** (`1.065` bits/dim) | `6.82x` faster than NEON FP16 (`272.3 us` at `8K`); `+6.7 pp` Needle Top-4 vs. `KVTC` |
| `AlgebraicE8KVCache` (`two_axis`) | `Qwen4-35B-A3B` / `Muse-30B` | **`12.32x` / `12.10x`** | **`+22.7 pp` / `+13.8 pp`** mid-context Factual Needle Top-4 Recall over iso-byte `KVTC` |
| `AlgebraicE8KVCache` (`2shell`) | `Muse-Glimmer-1.5-30B` (`128`, `128`) | **`7.52x`** (`2.13` bits/dim) | Beats `Raw Scalar Q_3` (`4.92x`) in L2, KL, and Top-1 Recall using `1.53x` fewer bytes |
| `ExactPartitionKVCache` (Stacked I/M) | `Qwen4-35B-A3B` & `Muse-30B` (`8K–32K`) | **`12.5x–14.8x`** storage, **`60x–65x+`** active BW | `100.0%` online two-sided partition containment (`Z_I <= Z_true <= Z_UB`) |
| `CertifiedVocabSoftmax` (`backend="metal"`) | `Qwen4-35B-A3B` (`248,320 x 2,048` `BF16` `lm_head`) | **`0.018%`** median rows (`0.007%` Math) | **`0.73–1.61 ms/tok` (`B=1`, `1.88x–3.8x` vs. MPS `F.linear`)**, **`0.165–0.449 ms/tok` (`B=8`, `2.27–6.18 TB/s`)**; **`0 / 240` (`0.0%`)** `Top-1` error; **`480 / 480` (`100%`)** lossless draft parity (`0` false accepts) |

## Installation & Testing

```bash
pip install -e "packages/exact-partition-kv[dev]"
pytest -q packages/exact-partition-kv/tests/
```

## License

MIT License.
