"""Exact-Partition Dyadic Carry-Tree Pre-RoPE KV Cache & HuggingFace-Compatible Cache Manager.

MIT License — Copyright (c) 2026 Jouni Helminen.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

BackgroundMode = Literal[
    "sparse_drop",
    "dyadic_mean",
    "i_projection",
    "dirichlet_cumulant",
    "m_projection",
]


def make_rope_thetas(d: int, base: float = 10000.0, rope_dims: Optional[int] = None) -> np.ndarray:
    """Return ``d / 2`` RoPE angular frequencies (with ``0.0`` on trailing NoPE planes if ``rope_dims < d``)."""
    if d <= 0 or d % 2 != 0:
        raise ValueError(f"d must be positive even, got {d}")
    r_dim = d if rope_dims is None else int(rope_dims)
    if r_dim < 0 or r_dim > d or r_dim % 2 != 0:
        raise ValueError(f"rope_dims must be even in [0, {d}], got {r_dim}")
    out = np.zeros(d // 2, dtype=np.float64)
    if r_dim > 0:
        m = np.arange(r_dim // 2, dtype=np.float64)
        out[: r_dim // 2] = base ** (-2.0 * m / float(r_dim))
    return out


def apply_rope(x: np.ndarray, pos: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    """Apply exact 2x2 interleaved RoPE rotation ``R(pos)`` to ``x (..., d)``."""
    x_f = np.asarray(x, dtype=np.float64)
    pos_f = np.asarray(pos, dtype=np.float64)
    angles = pos_f[..., None] * np.asarray(thetas, dtype=np.float64)
    c = np.cos(angles)
    s = np.sin(angles)
    x0 = x_f[..., 0::2]
    x1 = x_f[..., 1::2]
    out = np.empty_like(x_f)
    out[..., 0::2] = c * x0 - s * x1
    out[..., 1::2] = s * x0 + c * x1
    return out


def fwht_pow2_ortho(x: np.ndarray) -> np.ndarray:
    """Normalized orthogonal Fast Walsh-Hadamard Transform along last axis (power of 2)."""
    arr = np.asarray(x, dtype=np.float64).copy()
    n = arr.shape[-1]
    if n <= 1:
        return arr
    if n & (n - 1) != 0:
        raise ValueError(f"FWHT axis length must be a power of 2, got {n}")
    h = 1
    while h < n:
        view = arr.reshape(*arr.shape[:-1], n // (2 * h), 2, h)
        a = view[..., 0, :].copy()
        b = view[..., 1, :].copy()
        view[..., 0, :] = a + b
        view[..., 1, :] = a - b
        h <<= 1
    arr /= math.sqrt(float(n))
    return arr


def apply_frequency_respecting_block_hadamard(
    x: np.ndarray,
    *,
    rope_dims: Optional[int] = None,
    band_planes: int = 4,
) -> np.ndarray:
    """Self-adjoint orthogonal Block-Hadamard ``U`` respecting RoPE and NoPE subspaces."""
    arr = np.asarray(x, dtype=np.float64)
    d = arr.shape[-1]
    r_dim = d if rope_dims is None else int(rope_dims)
    if r_dim < 0 or r_dim > d or r_dim % 2 != 0:
        raise ValueError(f"Invalid rope_dims={r_dim} for d={d}")

    out = arr.copy()
    n_planes = r_dim // 2
    bp = max(1, int(band_planes))
    if bp & (bp - 1) != 0:
        raise ValueError(f"band_planes must be a power of 2, got {bp}")
    p_cursor = 0
    while p_cursor < n_planes:
        rem_p = n_planes - p_cursor
        cur_b = bp
        while cur_b > rem_p:
            cur_b >>= 1
        if cur_b > 1:
            sl = slice(2 * p_cursor, 2 * (p_cursor + cur_b))
            seg = out[..., sl].reshape(*out.shape[:-1], cur_b, 2)
            seg_t = np.swapaxes(seg, -2, -1)
            seg_h = np.swapaxes(fwht_pow2_ortho(seg_t), -2, -1)
            out[..., sl] = seg_h.reshape(*out.shape[:-1], 2 * cur_b)
        p_cursor += max(cur_b, 1)

    c_cursor = r_dim
    while c_cursor < d:
        rem_c = d - c_cursor
        blk = 1 << (rem_c.bit_length() - 1)
        if blk > 1:
            out[..., c_cursor : c_cursor + blk] = fwht_pow2_ortho(out[..., c_cursor : c_cursor + blk])
        c_cursor += blk
    return out


def uniform_quant_dequant(x: np.ndarray, bits: int) -> np.ndarray:
    """Symmetric-range affine uniform quantization ``Q_nu(x)`` along the last axis."""
    x_f = np.asarray(x, dtype=np.float64)
    if bits <= 0:
        return x_f.copy()
    x_min = np.min(x_f, axis=-1, keepdims=True)
    x_max = np.max(x_f, axis=-1, keepdims=True)
    levels = float((1 << bits) - 1)
    delta = (x_max - x_min) / levels
    safe_delta = np.where(delta > 0.0, delta, 1.0)
    q = np.clip(np.floor((x_f - x_min) / safe_delta + 0.5), 0.0, levels)
    return np.where(delta > 0.0, x_min + delta * q, x_min)


def quantize_dequantize_block_hadamard(
    x: np.ndarray,
    bits: int = 3,
    *,
    rope_dims: Optional[int] = None,
    band_planes: int = 4,
) -> np.ndarray:
    """Outlier-flattened ``Q_nu`` quantization in frequency-respecting Block-Hadamard basis."""
    rot = apply_frequency_respecting_block_hadamard(x, rope_dims=rope_dims, band_planes=band_planes)
    q_rot = uniform_quant_dequant(rot, bits)
    return apply_frequency_respecting_block_hadamard(q_rot, rope_dims=rope_dims, band_planes=band_planes)


def xnor_popcount_scores(
    q_mat: np.ndarray,
    k_mat: np.ndarray,
    *,
    use_block_hadamard: bool = True,
    rope_dims: Optional[int] = None,
    band_planes: int = 4,
) -> np.ndarray:
    """1-bit ``XNOR + POPC`` angular-calibrated similarity estimator."""
    q_f = np.asarray(q_mat, dtype=np.float64)
    k_f = np.asarray(k_mat, dtype=np.float64)
    if q_f.ndim == 1:
        q_f = q_f[None, :]
    if use_block_hadamard:
        q_h = apply_frequency_respecting_block_hadamard(q_f, rope_dims=rope_dims, band_planes=band_planes)
        k_h = apply_frequency_respecting_block_hadamard(k_f, rope_dims=rope_dims, band_planes=band_planes)
    else:
        q_h, k_h = q_f, k_f
    q_bits = np.where(q_h >= 0.0, 1.0, -1.0)
    k_bits = np.where(k_h >= 0.0, 1.0, -1.0)
    d = float(q_f.shape[-1])
    bipolar_cos = (q_bits @ k_bits.T) / d
    q_nrm = np.linalg.norm(q_f, axis=-1, keepdims=True)
    k_nrm = np.linalg.norm(k_f, axis=-1)[None, :]
    ang_cos = np.sin(0.5 * math.pi * np.clip(bipolar_cos, -1.0, 1.0))
    return (q_nrm * k_nrm) * ang_cos


def log_i0_fast(r: np.ndarray) -> np.ndarray:
    """Overflow-free ``log(I_0(r))`` for ``r >= 0`` (zero SciPy dependency)."""
    x = np.maximum(np.asarray(r, dtype=np.float64), 0.0)
    t = x / 3.75
    t2 = t * t
    i0_small = (
        1.0
        + 3.5156229 * t2
        + 3.0899424 * (t2**2)
        + 1.2067492 * (t2**3)
        + 0.2659732 * (t2**4)
        + 0.0360768 * (t2**5)
        + 0.0045813 * (t2**6)
    )
    safe_x = np.maximum(x, 3.75)
    u = 3.75 / safe_x
    poly_large = (
        0.39894228
        + 0.01328592 * u
        + 0.00225319 * (u**2)
        - 0.00157565 * (u**3)
        + 0.00916281 * (u**4)
        - 0.02057706 * (u**5)
        + 0.02635537 * (u**6)
        - 0.01647633 * (u**7)
        + 0.00392377 * (u**8)
    )
    large_val = safe_x - 0.5 * np.log(safe_x) + np.log(np.maximum(poly_large, 1e-30))
    return np.where(x <= 3.75, np.log(i0_small), large_val)


def dirichlet_kernels(thetas: np.ndarray, width: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 1st- and 2nd-harmonic Dirichlet RoPE phase-averaging kernels ``(alpha, beta)``."""
    L = max(float(width), 1.0)
    if L <= 1.0 + 1e-12:
        ones = np.ones_like(thetas, dtype=np.float64)
        return ones, ones
    half = 0.5 * thetas
    sin_half = np.sin(half)
    alpha = np.where(
        np.abs(sin_half) > 1e-12,
        np.sin(half * L) / (L * np.where(np.abs(sin_half) > 1e-12, sin_half, 1.0)),
        1.0,
    )
    sin_full = np.sin(thetas)
    beta = np.where(
        np.abs(sin_full) > 1e-12,
        np.sin(thetas * L) / (L * np.where(np.abs(sin_full) > 1e-12, sin_full, 1.0)),
        1.0,
    )
    return alpha, beta


@dataclass
class LRUStepDiagnostics:
    """Selection receipt for one ``PrimalDualLRUController.select_top_k`` step."""

    selected_ids: np.ndarray
    cache_misses: int
    dual_price: float


class PrimalDualLRUController:
    """Primal-Dual LRU hysteresis block selector reducing working-set thrashing misses.

    Gives resident blocks in the device working set a dual shadow-price bonus ``lambda_dual``
    updated online toward a target miss rate ``target_miss_rate``, evicting least-recently-used
    resident blocks only when a cold candidate exceeds the resident score + ``lambda_dual``.
    """

    def __init__(
        self,
        capacity_blocks: int = 16,
        *,
        hysteresis_bonus: float = 0.15,
        dual_lr: float = 0.05,
        target_miss_rate: float = 0.25,
    ) -> None:
        self.capacity = max(1, int(capacity_blocks))
        self.lambda_dual = max(0.0, float(hysteresis_bonus))
        self.dual_lr = float(dual_lr)
        self.target_miss_rate = float(target_miss_rate)
        self._resident_last_step: Dict[int, int] = {}
        self._step: int = 0
        self.total_misses: int = 0
        self.total_requests: int = 0

    def reset(self) -> None:
        self._resident_last_step.clear()
        self._step = 0
        self.total_misses = 0
        self.total_requests = 0

    def select_top_k(self, block_scores: np.ndarray, k: int) -> LRUStepDiagnostics:
        sc = np.asarray(block_scores, dtype=np.float64).reshape(-1)
        n_blk = sc.size
        k_eff = min(max(0, int(k)), n_blk)
        if k_eff == 0:
            return LRUStepDiagnostics(np.empty(0, dtype=np.int64), 0, self.lambda_dual)

        self._step += 1
        eff_scores = sc.copy()
        scale = max(float(np.std(sc)), 1e-6)
        for bid in self._resident_last_step:
            if 0 <= bid < n_blk:
                eff_scores[bid] += self.lambda_dual * scale

        chosen = np.sort(np.argpartition(eff_scores, -k_eff)[-k_eff:]).astype(np.int64)
        misses = 0
        for bid in chosen.tolist():
            if bid not in self._resident_last_step:
                misses += 1
                if len(self._resident_last_step) >= self.capacity:
                    lru_id = min(self._resident_last_step, key=lambda x: self._resident_last_step[x])
                    del self._resident_last_step[lru_id]
            self._resident_last_step[int(bid)] = self._step

        miss_rate = float(misses) / float(k_eff)
        self.lambda_dual = max(0.0, self.lambda_dual + self.dual_lr * (miss_rate - self.target_miss_rate))
        self.total_misses += misses
        self.total_requests += k_eff
        return LRUStepDiagnostics(chosen, misses, self.lambda_dual)


def gqa_shared_private_route(
    scores_gb: np.ndarray,
    k_shared: int,
    k_private: int = 0,
    *,
    lru_controller: Optional[PrimalDualLRUController] = None,
) -> Tuple[List[List[int]], List[int], int]:
    """GQA Shared-Union + Head-Private Block Routing."""
    sc = np.asarray(scores_gb, dtype=np.float64)
    if sc.ndim == 1:
        sc = sc[None, :]
    G, n_blk = sc.shape
    if n_blk == 0:
        return ([[] for _ in range(G)], [], 0)

    ks = min(max(0, int(k_shared)), n_blk)
    kg = min(max(0, int(k_private)), max(0, n_blk - ks))
    max_g_scores = np.max(sc, axis=0)
    misses = 0
    if ks > 0:
        if lru_controller is not None:
            step_diag = lru_controller.select_top_k(max_g_scores, ks)
            shared_ids = sorted(int(i) for i in step_diag.selected_ids.tolist())
            misses += int(step_diag.cache_misses)
        else:
            top_s = np.argpartition(max_g_scores, -ks)[-ks:]
            shared_ids = sorted(int(i) for i in top_s.tolist())
    else:
        shared_ids = []

    shared_set = set(shared_ids)
    union_set = set(shared_ids)
    if kg == 0:
        return ([list(shared_ids) for _ in range(G)], sorted(union_set), misses)

    rem_ids = np.array([b for b in range(n_blk) if b not in shared_set], dtype=np.int64)
    per_head: List[List[int]] = []
    for g in range(G):
        if rem_ids.size <= kg:
            priv = [int(i) for i in rem_ids.tolist()]
        else:
            s_rem = sc[g, rem_ids]
            top_p = rem_ids[np.argpartition(s_rem, -kg)[-kg:]]
            priv = [int(i) for i in top_p.tolist()]
        head_blks = sorted(shared_ids + priv)
        per_head.append(head_blks)
        union_set.update(priv)
    return per_head, sorted(union_set), misses


@dataclass
class AdditiveStats:
    """5-tuple additive sufficient statistics ``(m, S^k, S^v, S^p, S^{k2})``."""

    count: int
    sum_k: np.ndarray
    sum_v: np.ndarray
    sum_p: float
    sum_k2: np.ndarray

    def add(self, other: "AdditiveStats") -> "AdditiveStats":
        return AdditiveStats(
            count=self.count + other.count,
            sum_k=self.sum_k + other.sum_k,
            sum_v=self.sum_v + other.sum_v,
            sum_p=self.sum_p + other.sum_p,
            sum_k2=self.sum_k2 + other.sum_k2,
        )

    def sub(self, other: "AdditiveStats") -> "AdditiveStats":
        return AdditiveStats(
            count=self.count - other.count,
            sum_k=self.sum_k - other.sum_k,
            sum_v=self.sum_v - other.sum_v,
            sum_p=self.sum_p - other.sum_p,
            sum_k2=self.sum_k2 - other.sum_k2,
        )


@dataclass
class ChanBlockStats:
    """Shift-invariant centered Chan statistics ``(m, mean_k, m2_k, sum_v, mean_p, radius_k)``.

    Eliminates catastrophic floating-point cancellation in ``E[k^2] - E[k]^2`` under large
    channel offsets and maintains an ``O(1)`` triangle-inequality radius for online
    two-sided I/M-Sandwich partition certificates.
    """

    count: int
    mean_k: np.ndarray
    m2_k: np.ndarray
    sum_v: np.ndarray
    mean_p: float
    radius_k: float = 0.0
    mean_k_rot: Optional[np.ndarray] = None
    radius_k_rot: float = 0.0

    @classmethod
    def from_tokens(
        cls,
        ks: np.ndarray,
        vs: np.ndarray,
        positions: np.ndarray,
        *,
        dtype: Any = np.float64,
        thetas: Optional[np.ndarray] = None,
    ) -> "ChanBlockStats":
        dt = np.dtype(dtype)
        k_arr = np.asarray(ks, dtype=dt)
        v_arr = np.asarray(vs, dtype=np.float64)
        p_arr = np.asarray(positions, dtype=np.float64)
        if k_arr.ndim == 1:
            k_arr = k_arr[None, :]
            v_arr = v_arr[None, :]
        m = int(k_arr.shape[0])
        mean_k = np.mean(k_arr, axis=0).astype(dt)
        diff = (k_arr - mean_k[None, :]).astype(dt)
        m2_k = np.sum(diff * diff, axis=0).astype(dt)
        rad = (
            float(np.max(np.linalg.norm(ks.astype(np.float64) - mean_k.astype(np.float64)[None, :], axis=1)))
            if m > 1
            else 0.0
        )
        mean_rot: Optional[np.ndarray] = None
        rad_rot = 0.0
        if thetas is not None and m > 0:
            ks_rot = apply_rope(ks.astype(np.float64), p_arr, thetas)
            mean_rot = np.mean(ks_rot, axis=0).astype(dt)
            if m > 1:
                rad_rot = float(np.max(np.linalg.norm(ks_rot - mean_rot.astype(np.float64)[None, :], axis=1)))
        return cls(
            count=m,
            mean_k=mean_k,
            m2_k=m2_k,
            sum_v=np.sum(v_arr, axis=0),
            mean_p=float(np.mean(p_arr)) if m > 0 else 0.0,
            radius_k=rad,
            mean_k_rot=mean_rot,
            radius_k_rot=rad_rot,
        )

    def merge(self, other: "ChanBlockStats") -> "ChanBlockStats":
        """Associative shift-invariant Chan merge ``self ⋄ other``."""
        if self.count <= 0:
            return other
        if other.count <= 0:
            return self
        dt = self.mean_k.dtype
        m1 = float(self.count)
        m2 = float(other.count)
        mt = m1 + m2
        delta = other.mean_k.astype(np.float64) - self.mean_k.astype(np.float64)
        mean_k = (self.mean_k.astype(np.float64) + (m2 / mt) * delta).astype(dt)
        m2_k = (
            self.m2_k.astype(np.float64) + other.m2_k.astype(np.float64) + ((m1 * m2) / mt) * (delta * delta)
        ).astype(dt)
        d_norm = float(np.linalg.norm(delta))
        rad = max(self.radius_k + (m2 / mt) * d_norm, other.radius_k + (m1 / mt) * d_norm)
        mean_rot: Optional[np.ndarray] = None
        rad_rot = 0.0
        if self.mean_k_rot is not None and other.mean_k_rot is not None:
            d_rot = other.mean_k_rot.astype(np.float64) - self.mean_k_rot.astype(np.float64)
            mean_rot = (self.mean_k_rot.astype(np.float64) + (m2 / mt) * d_rot).astype(dt)
            d_rot_n = float(np.linalg.norm(d_rot))
            rad_rot = max(self.radius_k_rot + (m2 / mt) * d_rot_n, other.radius_k_rot + (m1 / mt) * d_rot_n)
        return ChanBlockStats(
            count=self.count + other.count,
            mean_k=mean_k,
            m2_k=np.maximum(m2_k, dt.type(0.0)),
            sum_v=self.sum_v + other.sum_v,
            mean_p=(m1 * self.mean_p + m2 * other.mean_p) / mt,
            radius_k=rad,
            mean_k_rot=mean_rot,
            radius_k_rot=rad_rot,
        )

    def excise(self, sub: "ChanBlockStats") -> "ChanBlockStats":
        """Exact shift-invariant Inverse-Chan excision ``self ⋄⁻¹ sub``."""
        if sub.count <= 0:
            return self
        mr_int = self.count - sub.count
        dt = self.mean_k.dtype
        if mr_int <= 0:
            z = np.zeros_like(self.mean_k)
            zr = np.zeros_like(self.mean_k_rot) if self.mean_k_rot is not None else None
            return ChanBlockStats(0, z, z.copy(), np.zeros_like(self.sum_v), 0.0, 0.0, zr, 0.0)
        m1 = float(self.count)
        m2 = float(sub.count)
        mr = float(mr_int)
        delta_f = sub.mean_k.astype(np.float64) - self.mean_k.astype(np.float64)
        mean_rem = (self.mean_k.astype(np.float64) - (m2 / mr) * delta_f).astype(dt)
        m2_rem = self.m2_k.astype(np.float64) - sub.m2_k.astype(np.float64) - ((m1 * m2) / mr) * (delta_f * delta_f)
        rad_rem = self.radius_k + (m2 / mr) * float(np.linalg.norm(delta_f))
        mean_rot_rem: Optional[np.ndarray] = None
        rad_rot_rem = 0.0
        if self.mean_k_rot is not None and sub.mean_k_rot is not None:
            d_rot_f = sub.mean_k_rot.astype(np.float64) - self.mean_k_rot.astype(np.float64)
            mean_rot_rem = (self.mean_k_rot.astype(np.float64) - (m2 / mr) * d_rot_f).astype(dt)
            rad_rot_rem = self.radius_k_rot + (m2 / mr) * float(np.linalg.norm(d_rot_f))
        return ChanBlockStats(
            count=mr_int,
            mean_k=mean_rem,
            m2_k=np.maximum(m2_rem, 0.0).astype(dt),
            sum_v=self.sum_v - sub.sum_v,
            mean_p=(m1 * self.mean_p - m2 * sub.mean_p) / mr,
            radius_k=rad_rem,
            mean_k_rot=mean_rot_rem,
            radius_k_rot=rad_rot_rem,
        )


@dataclass
class DyadicBucket:
    """One binary-counter carry-tree bucket covering contiguous ``[start, end)``."""

    level: int
    start: int
    end: int
    stats: AdditiveStats
    chan_stats: Optional[ChanBlockStats] = None


@dataclass
class AttentionDiagnostics:
    """Exact partition accounting, online I/M-Sandwich certificate, and attention output."""

    output: np.ndarray
    hot_count: int
    retrieved_count: int
    background_token_count: int
    num_dyadic_buckets: int
    selected_block_ids: List[int]
    max_compacted_pos: int
    im_kl_bound: float = 0.0
    certified_l2_bound: float = 0.0
    log_z_est: float = 0.0
    log_z_lower_i: float = 0.0
    log_z_upper_ub: float = 0.0
    unique_blocks_fetched: int = 0
    cache_misses: int = 0


class ExactPartitionKVCache:
    """Exact-Partition Dyadic Carry-Tree Pre-RoPE KV Cache with Inverse-Chan & I/M-Sandwich."""

    def __init__(
        self,
        d: int,
        sink_len: int = 4,
        block_size: int = 16,
        window_blocks: int = 4,
        top_k_blocks: int = 8,
        rope_base: float = 10000.0,
        quant_kv_bits: int = 4,
        quant_centroid_bits: int = 4,
        *,
        rope_dims: Optional[int] = None,
        use_inverse_chan: bool = True,
        use_block_hadamard_quant: bool = True,
        hadamard_band_planes: int = 4,
        subblocks_r: int = 2,
    ) -> None:
        self.d = int(d)
        self.S = int(sink_len)
        self.B = int(block_size)
        self.W_B = int(window_blocks)
        self.k = int(top_k_blocks)
        self.rope_dims = self.d if rope_dims is None else int(rope_dims)
        self.thetas = make_rope_thetas(d, base=rope_base, rope_dims=self.rope_dims)
        self.quant_kv_bits = int(quant_kv_bits)
        self.quant_centroid_bits = int(quant_centroid_bits)
        self.use_inverse_chan = bool(use_inverse_chan)
        self.use_block_hadamard_quant = bool(use_block_hadamard_quant)
        self.hadamard_band_planes = int(hadamard_band_planes)
        self.subblocks_r = max(1, int(subblocks_r))

        sub_width = max(self.B // self.subblocks_r, 1)
        plane_mask = (self.thetas * float(max(sub_width - 1, 0))) < (0.5 * math.pi)
        self.pi_b_mask = np.repeat(plane_mask.astype(np.float64), 2)

        self._k0_list: List[np.ndarray] = []
        self._v_list: List[np.ndarray] = []
        self._k0_q_list: List[np.ndarray] = []
        self._v_q_list: List[np.ndarray] = []
        self._block_stats: List[AdditiveStats] = []
        self._block_chan_stats: List[ChanBlockStats] = []
        self._block_q4_desc: List[np.ndarray] = []
        self._block_sub_descs: List[np.ndarray] = []
        self._dyadic_buckets: List[DyadicBucket] = []
        self._committed_middle_tokens: int = 0

    @property
    def seq_len(self) -> int:
        return len(self._k0_list)

    def reset(self) -> None:
        self._k0_list.clear()
        self._v_list.clear()
        self._k0_q_list.clear()
        self._v_q_list.clear()
        self._block_stats.clear()
        self._block_chan_stats.clear()
        self._block_q4_desc.clear()
        self._block_sub_descs.clear()
        self._dyadic_buckets.clear()
        self._committed_middle_tokens = 0

    def crop(self, max_length: int) -> None:
        """Crop cached sequence length to ``max_length`` tokens and rebuild carry tree cleanly."""
        max_len = max(0, int(max_length))
        if max_len >= self.seq_len:
            return
        if max_len == 0:
            self.reset()
            return
        k_keep = np.stack(self._k0_list[:max_len], axis=0)
        v_keep = np.stack(self._v_list[:max_len], axis=0)
        self.reset()
        self.append_pre_rope(k_keep, v_keep)

    def _push_token_to_carry_tree(self, pos: int, k0: np.ndarray, v: np.ndarray) -> None:
        k0_rot = apply_rope(k0[None, :], np.array([float(pos)], dtype=np.float64), self.thetas)[0]
        bucket = DyadicBucket(
            level=0,
            start=pos,
            end=pos + 1,
            stats=AdditiveStats(1, k0.copy(), v.copy(), float(pos), k0 * k0),
            chan_stats=ChanBlockStats(
                count=1,
                mean_k=k0.copy(),
                m2_k=np.zeros_like(k0),
                sum_v=v.copy(),
                mean_p=float(pos),
                radius_k=0.0,
                mean_k_rot=k0_rot,
                radius_k_rot=0.0,
            ),
        )
        while self._dyadic_buckets and self._dyadic_buckets[-1].level == bucket.level:
            prev = self._dyadic_buckets.pop()
            merged_chan = (
                prev.chan_stats.merge(bucket.chan_stats)
                if (prev.chan_stats is not None and bucket.chan_stats is not None)
                else None
            )
            bucket = DyadicBucket(
                level=prev.level + 1,
                start=prev.start,
                end=bucket.end,
                stats=prev.stats.add(bucket.stats),
                chan_stats=merged_chan,
            )
        self._dyadic_buckets.append(bucket)
        self._committed_middle_tokens += 1

    def _compute_hot_boundary(self, t: int) -> Tuple[int, int]:
        b_all = max(t - self.S, 0) // self.B
        b_t = b_all + 1 - min(b_all + 1, self.W_B)
        return b_t, self.S + b_t * self.B

    def append_pre_rope(self, k0_seq: np.ndarray, v_seq: np.ndarray) -> None:
        """Append one or more pre-RoPE ``(k0, v)`` tokens of shape ``(..., d)``."""
        k0_arr = np.asarray(k0_seq, dtype=np.float64)
        v_arr = np.asarray(v_seq, dtype=np.float64)
        if k0_arr.ndim == 1:
            k0_arr = k0_arr[None, :]
            v_arr = v_arr[None, :]
        if k0_arr.shape != v_arr.shape or k0_arr.shape[1] != self.d:
            raise ValueError(f"Expected matching (T, {self.d}) arrays, got {k0_arr.shape} vs {v_arr.shape}")

        if self.use_block_hadamard_quant:
            q_k = quantize_dequantize_block_hadamard(
                k0_arr, self.quant_kv_bits, rope_dims=self.rope_dims, band_planes=self.hadamard_band_planes
            )
            q_v = quantize_dequantize_block_hadamard(
                v_arr, self.quant_kv_bits, rope_dims=0, band_planes=self.hadamard_band_planes
            )
        else:
            q_k = uniform_quant_dequant(k0_arr, self.quant_kv_bits)
            q_v = uniform_quant_dequant(v_arr, self.quant_kv_bits)

        for i in range(k0_arr.shape[0]):
            t = len(self._k0_list)
            self._k0_list.append(k0_arr[i].copy())
            self._v_list.append(v_arr[i].copy())
            self._k0_q_list.append(q_k[i].copy())
            self._v_q_list.append(q_v[i].copy())

            b_t, _ = self._compute_hot_boundary(t)
            while len(self._block_stats) < b_t:
                n = len(self._block_stats)
                lo = self.S + n * self.B
                hi = lo + self.B
                ks = np.stack(self._k0_list[lo:hi], axis=0)
                vs = np.stack(self._v_list[lo:hi], axis=0)
                ps = np.arange(lo, hi, dtype=np.float64)
                self._block_stats.append(
                    AdditiveStats(self.B, np.sum(ks, axis=0), np.sum(vs, axis=0), float(np.sum(ps)), np.sum(ks * ks, axis=0))
                )
                self._block_chan_stats.append(ChanBlockStats.from_tokens(ks, vs, ps, thetas=self.thetas))

                u = ks * self.pi_b_mask[None, :]
                norms = np.linalg.norm(u, axis=1, keepdims=True)
                u_hat = np.divide(u, np.maximum(norms, 1e-12))
                raw_desc = float(np.mean(norms)) * np.mean(u_hat, axis=0)
                if self.use_block_hadamard_quant:
                    q_desc_fn = lambda vec: quantize_dequantize_block_hadamard(
                        vec, self.quant_centroid_bits, rope_dims=self.rope_dims, band_planes=self.hadamard_band_planes
                    )
                else:
                    q_desc_fn = lambda vec: uniform_quant_dequant(vec, self.quant_centroid_bits)
                self._block_q4_desc.append(self.pi_b_mask * q_desc_fn(raw_desc))

                sub_list: List[np.ndarray] = []
                sub_step = max(self.B // self.subblocks_r, 1)
                for sb_lo in range(0, self.B, sub_step):
                    u_sb = u[sb_lo : sb_lo + sub_step]
                    n_sb = np.linalg.norm(u_sb, axis=1, keepdims=True)
                    uh_sb = np.divide(u_sb, np.maximum(n_sb, 1e-12))
                    rd_sb = float(np.mean(n_sb)) * np.mean(uh_sb, axis=0)
                    sub_list.append(self.pi_b_mask * q_desc_fn(rd_sb))
                self._block_sub_descs.append(np.stack(sub_list, axis=0))

                for pos in range(lo, hi):
                    self._push_token_to_carry_tree(pos, self._k0_list[pos], self._v_list[pos])

    def _score_candidate_blocks(
        self,
        q0: np.ndarray,
        num_cand: int,
        *,
        use_xnor_popcount: bool = False,
    ) -> np.ndarray:
        if num_cand <= 0:
            return np.zeros((q0.shape[0], 0), dtype=np.float64)
        q_filt = q0 * self.pi_b_mask[None, :]
        if self.subblocks_r > 1 and len(self._block_sub_descs) >= num_cand:
            sub_mat = np.stack(self._block_sub_descs[:num_cand], axis=0)
            flat_sub = sub_mat.reshape(-1, self.d)
            if use_xnor_popcount:
                flat_sc = xnor_popcount_scores(
                    q_filt, flat_sub, use_block_hadamard=True, rope_dims=self.rope_dims, band_planes=self.hadamard_band_planes
                )
            else:
                flat_sc = q_filt @ flat_sub.T
            return np.max(flat_sc.reshape(q0.shape[0], num_cand, sub_mat.shape[1]), axis=2)

        desc_mat = np.stack(self._block_q4_desc[:num_cand], axis=0)
        if use_xnor_popcount:
            return xnor_popcount_scores(
                q_filt, desc_mat, use_block_hadamard=True, rope_dims=self.rope_dims, band_planes=self.hadamard_band_planes
            )
        return q_filt @ desc_mat.T

    def _resolve_bucket_chan_stats(
        self,
        bucket: DyadicBucket,
        selected_set: set[int],
    ) -> Optional[ChanBlockStats]:
        """Return exact remaining ``ChanBlockStats`` on ``bucket \\ U_t`` using ``min(|sel|, |unsel|)`` ops."""
        if bucket.chan_stats is None:
            return None
        aligned = ((bucket.start - self.S) % self.B == 0) and ((bucket.end - self.S) % self.B == 0)
        if aligned:
            b_lo = (bucket.start - self.S) // self.B
            b_hi = (bucket.end - self.S) // self.B
            sel_in = [bid for bid in range(b_lo, b_hi) if bid in selected_set]
            if not sel_in:
                return bucket.chan_stats
            unsel_in = [bid for bid in range(b_lo, b_hi) if bid not in selected_set]
            if not unsel_in:
                return None
            if len(unsel_in) <= len(sel_in):
                cst_m = self._block_chan_stats[unsel_in[0]]
                for bid in unsel_in[1:]:
                    cst_m = cst_m.merge(self._block_chan_stats[bid])
                return cst_m
            cst_e = bucket.chan_stats
            for bid in sel_in:
                cst_e = cst_e.excise(self._block_chan_stats[bid])
            return cst_e if cst_e.count > 0 else None

        cst = bucket.chan_stats
        for bid in sorted(selected_set):
            blk_start = self.S + bid * self.B
            if bucket.start <= blk_start < bucket.end:
                cst = cst.excise(self._block_chan_stats[bid])
        return cst if cst.count > 0 else None

    def attend(
        self,
        q0_group: np.ndarray,
        mode: BackgroundMode = "m_projection",
        compact_positions: bool = False,
        use_quantized_u: bool = False,
        *,
        use_xnor_popcount: bool = False,
        lru_controller: Optional[PrimalDualLRUController] = None,
        k_shared: Optional[int] = None,
        k_private: int = 0,
        explicit_selected_blocks: Optional[Sequence[int]] = None,
    ) -> AttentionDiagnostics:
        """Evaluate exact-partition attention and online I/M-Sandwich certificate at ``t = seq_len - 1``."""
        q0 = np.asarray(q0_group, dtype=np.float64)
        if q0.ndim == 1:
            q0 = q0[None, :]
        G, d = q0.shape
        if d != self.d:
            raise ValueError(f"Expected query dim {self.d}, got {d}")
        t = self.seq_len - 1
        if t < 0:
            raise RuntimeError("Cannot attend on an empty ExactPartitionKVCache.")

        b_t, s_t = self._compute_hot_boundary(t)
        sink_end = min(self.S, t + 1)

        num_cand = b_t
        cache_misses = 0
        unique_fetched = 0
        per_head_blocks: Optional[List[List[int]]] = None

        if explicit_selected_blocks is not None:
            selected_blocks = sorted(set(int(i) for i in explicit_selected_blocks if 0 <= int(i) < num_cand))
            unique_fetched = len(selected_blocks)
        elif num_cand > 0 and (self.k > 0 or (k_shared is not None and (k_shared + k_private) > 0)):
            scores_g = self._score_candidate_blocks(q0, num_cand, use_xnor_popcount=use_xnor_popcount)
            ks_eff = self.k if k_shared is None else int(k_shared)
            if k_private > 0 and G > 1:
                per_head_blocks, union_blocks, cache_misses = gqa_shared_private_route(
                    scores_g, ks_eff, k_private, lru_controller=lru_controller
                )
                selected_blocks = union_blocks
                unique_fetched = len(union_blocks)
            else:
                _, selected_blocks, cache_misses = gqa_shared_private_route(
                    scores_g, min(ks_eff, num_cand), 0, lru_controller=lru_controller
                )
                unique_fetched = len(selected_blocks)
        else:
            selected_blocks = []

        if per_head_blocks is not None and k_private > 0:
            head_outs: List[np.ndarray] = []
            max_kl = 0.0
            max_l2 = 0.0
            last_diag: Optional[AttentionDiagnostics] = None
            for g in range(G):
                dg = self.attend(
                    q0[g : g + 1],
                    mode=mode,
                    compact_positions=compact_positions,
                    use_quantized_u=use_quantized_u,
                    explicit_selected_blocks=per_head_blocks[g],
                )
                head_outs.append(dg.output[0])
                max_kl = max(max_kl, dg.im_kl_bound)
                max_l2 = max(max_l2, dg.certified_l2_bound)
                last_diag = dg
            assert last_diag is not None
            return AttentionDiagnostics(
                output=np.stack(head_outs, axis=0),
                hot_count=last_diag.hot_count,
                retrieved_count=last_diag.retrieved_count,
                background_token_count=last_diag.background_token_count,
                num_dyadic_buckets=last_diag.num_dyadic_buckets,
                selected_block_ids=selected_blocks,
                max_compacted_pos=last_diag.max_compacted_pos,
                im_kl_bound=max_kl,
                certified_l2_bound=max_l2,
                log_z_est=last_diag.log_z_est,
                log_z_lower_i=last_diag.log_z_lower_i,
                log_z_upper_ub=last_diag.log_z_upper_ub,
                unique_blocks_fetched=unique_fetched,
                cache_misses=cache_misses,
            )

        hot_sink_idx = list(range(0, sink_end))
        hot_win_idx = list(range(max(s_t, sink_end), t + 1))
        hot_idx = hot_sink_idx + hot_win_idx

        fine_k0: List[np.ndarray] = []
        fine_v: List[np.ndarray] = []
        fine_pos: List[int] = []

        for j in hot_sink_idx:
            fine_k0.append(self._k0_list[j])
            fine_v.append(self._v_list[j])
            fine_pos.append(j)

        retrieved_count = 0
        for r, blk_id in enumerate(selected_blocks):
            lo = self.S + blk_id * self.B
            for offset in range(self.B):
                j = lo + offset
                if use_quantized_u:
                    fine_k0.append(self._k0_q_list[j])
                    fine_v.append(self._v_q_list[j])
                else:
                    fine_k0.append(self._k0_list[j])
                    fine_v.append(self._v_list[j])
                fine_pos.append(self.S + r * self.B + offset if compact_positions else j)
                retrieved_count += 1

        base_win_pos = self.S + len(selected_blocks) * self.B
        for j in hot_win_idx:
            fine_k0.append(self._k0_list[j])
            fine_v.append(self._v_list[j])
            fine_pos.append(base_win_pos + (j - s_t) if compact_positions else j)

        q_pos_eff = (base_win_pos + (t - s_t)) if (compact_positions and t >= s_t) else t
        fine_k0_arr = np.stack(fine_k0, axis=0)
        fine_v_arr = np.stack(fine_v, axis=0)
        fine_pos_arr = np.asarray(fine_pos, dtype=np.float64)

        q_rot_fine = apply_rope(q0, np.full((G,), float(q_pos_eff)), self.thetas)
        k_rot_fine = apply_rope(fine_k0_arr, fine_pos_arr, self.thetas)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d))
        fine_logits = (q_rot_fine @ k_rot_fine.T) * inv_sqrt_d

        bg_logits_list: List[np.ndarray] = []
        bg_i_logits_list: List[np.ndarray] = []
        bg_ub_logits_list: List[np.ndarray] = []
        bg_vals_list: List[np.ndarray] = []
        bg_token_count = 0
        q_norms_g = np.linalg.norm(q0, axis=1)
        v_max_est = float(np.max(np.linalg.norm(fine_v_arr, axis=1))) if fine_v_arr.shape[0] > 0 else 1.0

        if mode != "sparse_drop" and self._dyadic_buckets:
            selected_set = set(selected_blocks)
            sub_map: Dict[int, List[int]] = {}
            if not self.use_inverse_chan:
                for blk_id in selected_blocks:
                    blk_start = self.S + blk_id * self.B
                    for b_idx, bucket in enumerate(self._dyadic_buckets):
                        if bucket.start <= blk_start < bucket.end:
                            sub_map.setdefault(b_idx, []).append(blk_id)
                            break

            for b_idx, bucket in enumerate(self._dyadic_buckets):
                if self.use_inverse_chan and bucket.chan_stats is not None:
                    cst_opt = self._resolve_bucket_chan_stats(bucket, selected_set)
                    if cst_opt is None or cst_opt.count <= 0:
                        continue
                    cst = cst_opt
                    bg_token_count += cst.count
                    m_b = float(cst.count)
                    k_bar = cst.mean_k.astype(np.float64)
                    v_bar = cst.sum_v / m_b
                    p_bar = float(cst.mean_p)
                    var_k = np.maximum(cst.m2_k.astype(np.float64) / m_b, 0.0)
                    rad_k = float(cst.radius_k)
                    k_bar_rot = cst.mean_k_rot.astype(np.float64) if cst.mean_k_rot is not None else None
                    rad_k_rot = float(cst.radius_k_rot)
                else:
                    st = bucket.stats
                    for blk_id in sub_map.get(b_idx, ()):
                        st = st.sub(self._block_stats[blk_id])
                    if st.count <= 0:
                        continue
                    bg_token_count += st.count
                    m_b = float(st.count)
                    k_bar = st.sum_k / m_b
                    v_bar = st.sum_v / m_b
                    p_bar = st.sum_p / m_b
                    var_k = np.maximum(st.sum_k2 / m_b - k_bar * k_bar, 0.0)
                    rad_k = float(bucket.chan_stats.radius_k) if bucket.chan_stats is not None else 0.0
                    k_bar_rot = None
                    rad_k_rot = 0.0

                v_max_est = max(v_max_est, float(np.linalg.norm(v_bar)))
                q_tilde = apply_rope(q0, np.full((G,), float(t) - p_bar), self.thetas)
                width = float(bucket.end - bucket.start)
                alpha, beta = dirichlet_kernels(self.thetas, width)

                q0_even, q0_odd = q_tilde[:, 0::2], q_tilde[:, 1::2]
                mu_e, mu_o = k_bar[0::2], k_bar[1::2]
                var_e, var_o = var_k[0::2], var_k[1::2]

                pair_dot = q0_even * mu_e[None, :] + q0_odd * mu_o[None, :]
                dirichlet_dot = np.sum(alpha[None, :] * pair_dot, axis=1) * inv_sqrt_d
                exact_post_rope_dot = (
                    (q_rot_fine @ k_bar_rot) * inv_sqrt_d
                    if (not compact_positions and k_bar_rot is not None)
                    else dirichlet_dot
                )

                q_plane_norm = np.sqrt(q0_even * q0_even + q0_odd * q0_odd)
                mu_plane_norm = np.sqrt(mu_e * mu_e + mu_o * mu_o)
                spin_amp = np.sqrt(np.maximum(1.0 - alpha * alpha, 0.0))[None, :] * (
                    q_plane_norm * mu_plane_norm[None, :] * inv_sqrt_d
                )
                delta_spin = np.sum(log_i0_fast(spin_amp), axis=1)

                v_par = (q0_even * q0_even) * var_e[None, :] + (q0_odd * q0_odd) * var_o[None, :]
                v_perp = (q0_odd * q0_odd) * var_e[None, :] + (q0_even * q0_even) * var_o[None, :]
                v_avg = 0.5 * (1.0 + beta[None, :]) * v_par + 0.5 * (1.0 - beta[None, :]) * v_perp
                delta_var = (0.5 / float(self.d)) * np.sum(v_avg, axis=1)

                if not compact_positions and k_bar_rot is not None:
                    r_tot_g = np.maximum(q_norms_g * rad_k_rot * inv_sqrt_d, 0.0)
                else:
                    half_span = 0.5 * max(width - 1.0, 0.0) * self.thetas
                    rot_op_rad = np.where(
                        (half_span < math.pi) & (alpha >= 0.0),
                        np.sqrt(np.maximum(1.0 - 2.0 * alpha * np.cos(half_span) + alpha * alpha, 0.0)),
                        1.0 + np.abs(alpha),
                    )
                    r_rot_g = np.sum(rot_op_rad[None, :] * q_plane_norm * mu_plane_norm[None, :], axis=1) * inv_sqrt_d
                    r_tot_g = np.maximum(r_rot_g + q_norms_g * rad_k * inv_sqrt_d, 0.0)

                var_tot_g = 2.0 * delta_var + 0.5 * np.sum(spin_amp * spin_amp, axis=1)
                r_cap = np.minimum(r_tot_g, 60.0)
                sm = r_cap < 1e-3
                sr = np.where(sm, 1.0, r_cap)
                b_coeff = np.where(sm, 0.5 + r_cap / 6.0, (np.expm1(sr) - sr) / (sr * sr))
                ub_bennett = np.where(r_tot_g <= 60.0, np.log1p(b_coeff * var_tot_g), r_tot_g)
                ub_cosh = r_tot_g + np.log1p(np.exp(-2.0 * r_tot_g)) - math.log(2.0)
                delta_ub_g = np.maximum(np.minimum(ub_bennett, ub_cosh), 0.0)

                bg_i_logits_list.append(math.log(m_b) + exact_post_rope_dot)
                bg_ub_logits_list.append(math.log(m_b) + exact_post_rope_dot + delta_ub_g)

                if mode == "dyadic_mean":
                    dot = (q_tilde @ k_bar) * inv_sqrt_d
                    delta = np.zeros((G,), dtype=np.float64)
                elif mode == "i_projection":
                    dot = exact_post_rope_dot
                    delta = np.zeros((G,), dtype=np.float64)
                elif mode in ("m_projection", "dirichlet_cumulant"):
                    dot = exact_post_rope_dot if not compact_positions else dirichlet_dot
                    delta = np.minimum(delta_spin + delta_var, delta_ub_g)
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                bg_logits_list.append(math.log(m_b) + dot + delta)
                bg_vals_list.append(v_bar)

        if bg_logits_list:
            bg_logits = np.stack(bg_logits_list, axis=1)
            bg_i_logits = np.stack(bg_i_logits_list, axis=1)
            bg_ub_logits = np.stack(bg_ub_logits_list, axis=1)
            bg_vals = np.stack(bg_vals_list, axis=0)
            all_logits = np.concatenate([fine_logits, bg_logits], axis=1)
            all_vals = np.concatenate([fine_v_arr, bg_vals], axis=0)

            all_i = np.concatenate([fine_logits, bg_i_logits], axis=1)
            all_ub = np.concatenate([fine_logits, bg_ub_logits], axis=1)
            mi = np.max(all_i, axis=1, keepdims=True)
            mub = np.max(all_ub, axis=1, keepdims=True)
            lzi = mi[:, 0] + np.log(np.sum(np.exp(all_i - mi), axis=1))
            lzub = np.maximum(mub[:, 0] + np.log(np.sum(np.exp(all_ub - mub), axis=1)), lzi)
            im_kl = float(np.max(lzub - lzi))
            cert_l2 = v_max_est * math.sqrt(2.0 * max(im_kl, 0.0))
            log_z_i_val = float(lzi[0])
            log_z_ub_val = float(lzub[0])
        else:
            all_logits = fine_logits
            all_vals = fine_v_arr
            mf = np.max(fine_logits, axis=1, keepdims=True)
            lzf = float(mf[0, 0] + np.log(np.sum(np.exp(fine_logits[0] - mf[0, 0]))))
            im_kl = 0.0
            cert_l2 = 0.0
            log_z_i_val = lzf
            log_z_ub_val = lzf

        m_max = np.max(all_logits, axis=1, keepdims=True)
        weights = np.exp(all_logits - m_max)
        z_est_sum = np.sum(weights, axis=1, keepdims=True)
        log_z_est_val = float(m_max[0, 0] + math.log(float(z_est_sum[0, 0])))
        weights /= z_est_sum
        out = weights @ all_vals

        return AttentionDiagnostics(
            output=out,
            hot_count=len(hot_idx),
            retrieved_count=retrieved_count,
            background_token_count=bg_token_count,
            num_dyadic_buckets=len(self._dyadic_buckets),
            selected_block_ids=selected_blocks,
            max_compacted_pos=int(max(int(np.max(fine_pos_arr)), int(q_pos_eff))),
            im_kl_bound=im_kl,
            certified_l2_bound=cert_l2,
            log_z_est=log_z_est_val,
            log_z_lower_i=log_z_i_val,
            log_z_upper_ub=log_z_ub_val,
            unique_blocks_fetched=unique_fetched,
            cache_misses=cache_misses,
        )

    def attend_anytime(
        self,
        q0_group: np.ndarray,
        *,
        target_kl_eps: float = 0.05,
        min_k_blocks: int = 1,
        max_k_blocks: int = 32,
        mode: BackgroundMode = "m_projection",
        compact_positions: bool = False,
        use_quantized_u: bool = False,
    ) -> AttentionDiagnostics:
        """Anytime Branch-and-Bound drill-down into highest-gap cold dyadic buckets until ``im_kl_bound <= target_kl_eps``."""
        q0 = np.asarray(q0_group, dtype=np.float64)
        if q0.ndim == 1:
            q0 = q0[None, :]
        t = self.seq_len - 1
        b_t, _ = self._compute_hot_boundary(t)
        if b_t <= 0:
            return self.attend(q0, mode=mode, compact_positions=compact_positions, use_quantized_u=use_quantized_u)

        scores_g = self._score_candidate_blocks(q0, b_t)
        blk_scores = np.max(scores_g, axis=0)
        k_init = min(max(0, int(min_k_blocks)), b_t)
        k_cap = min(max(k_init, int(max_k_blocks)), b_t)
        chosen = set(int(i) for i in np.argsort(-blk_scores)[:k_init].tolist()) if k_init > 0 else set()

        diag = self.attend(
            q0,
            mode=mode,
            compact_positions=compact_positions,
            use_quantized_u=use_quantized_u,
            explicit_selected_blocks=sorted(chosen),
        )
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d))
        q_norms_g = np.linalg.norm(q0, axis=1)
        q_rot = apply_rope(q0, np.full((q0.shape[0],), float(t)), self.thetas)

        while diag.im_kl_bound > float(target_kl_eps) and len(chosen) < k_cap:
            best_b_idx = -1
            best_log_gap = -1e30
            best_unselected_blks: List[int] = []

            for b_idx, bucket in enumerate(self._dyadic_buckets):
                b_lo_blk = max(0, (bucket.start - self.S) // self.B)
                b_hi_blk = min(b_t, (bucket.end - self.S) // self.B)
                unsel = [bid for bid in range(b_lo_blk, b_hi_blk) if bid not in chosen]
                if not unsel or bucket.chan_stats is None:
                    continue

                cst_opt = self._resolve_bucket_chan_stats(bucket, chosen)
                if cst_opt is None or cst_opt.count <= 0:
                    continue
                cst = cst_opt

                m_b = float(cst.count)
                k_bar_rot = cst.mean_k_rot.astype(np.float64) if cst.mean_k_rot is not None else cst.mean_k.astype(np.float64)
                dot = (q_rot @ k_bar_rot) * inv_sqrt_d
                r_tot = np.maximum(q_norms_g * float(cst.radius_k_rot) * inv_sqrt_d, 0.0)
                d_ub = np.maximum(r_tot + np.log1p(np.exp(-2.0 * r_tot)) - math.log(2.0), 0.0)
                expm1_log = np.where(d_ub > 20.0, d_ub, np.log(np.maximum(np.expm1(d_ub), 1e-30)))
                gap_g = math.log(m_b) + float(np.max(dot + expm1_log))
                if gap_g > best_log_gap:
                    best_log_gap = gap_g
                    best_b_idx = b_idx
                    best_unselected_blks = unsel

            if best_b_idx < 0 or not best_unselected_blks:
                break
            best_blk = max(best_unselected_blks, key=lambda bid: float(blk_scores[bid]))
            chosen.add(int(best_blk))
            diag = self.attend(
                q0,
                mode=mode,
                compact_positions=compact_positions,
                use_quantized_u=use_quantized_u,
                explicit_selected_blocks=sorted(chosen),
            )

        return diag


def exact_dense_rope_attention(
    q0_group: np.ndarray,
    k0_seq: np.ndarray,
    v_seq: np.ndarray,
    thetas: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Exact full-sequence causal RoPE attention and ``log Z`` at ``t = len(k0_seq) - 1``."""
    q0 = np.asarray(q0_group, dtype=np.float64)
    if q0.ndim == 1:
        q0 = q0[None, :]
    T, d = k0_seq.shape
    t = T - 1
    pos = np.arange(T, dtype=np.float64)
    q_rot = apply_rope(q0, np.full((q0.shape[0],), float(t)), thetas)
    k_rot = apply_rope(k0_seq, pos, thetas)
    logits = (q_rot @ k_rot.T) / math.sqrt(float(d))
    m = np.max(logits, axis=1, keepdims=True)
    w_unnorm = np.exp(logits - m)
    z_sum = np.sum(w_unnorm, axis=1, keepdims=True)
    log_z0 = float(m[0, 0] + math.log(float(z_sum[0, 0])))
    return (w_unnorm / z_sum) @ v_seq, log_z0


class HFExactPartitionCache:
    """Drop-in HuggingFace ``Cache``-compatible multi-layer, multi-head exact-partition KV manager.

    Accepts ``(batch, n_kv_heads, seq_len, head_dim)`` tensors in either ``numpy.ndarray`` or
    ``torch.Tensor`` format and exposes the standard HuggingFace ``Cache`` protocol:
      - ``update(key_states, value_states, layer_idx, cache_kwargs=None)``
      - ``get_seq_length(layer_idx=0)``
      - ``get_max_cache_shape()``
      - ``get_usable_length(new_seq_length, layer_idx=0)``
      - ``crop(max_length)``
      - ``reset()``
      - ``attend(query_states, layer_idx, mode="m_projection", anytime_kl_eps=None)``
    """

    def __init__(
        self,
        head_dim: int,
        *,
        sink_len: int = 4,
        block_size: int = 16,
        window_blocks: int = 4,
        top_k_blocks: int = 8,
        rope_base: float = 10000.0,
        rope_dims: Optional[int] = None,
        quant_kv_bits: int = 4,
        use_dual_lru: bool = False,
    ) -> None:
        self.head_dim = int(head_dim)
        self.sink_len = int(sink_len)
        self.block_size = int(block_size)
        self.window_blocks = int(window_blocks)
        self.top_k_blocks = int(top_k_blocks)
        self.rope_base = float(rope_base)
        self.rope_dims = head_dim if rope_dims is None else int(rope_dims)
        self.quant_kv_bits = int(quant_kv_bits)
        self.use_dual_lru = bool(use_dual_lru)

        self._layers: Dict[int, List[List[ExactPartitionKVCache]]] = {}
        self._lrus: Dict[Tuple[int, int, int], PrimalDualLRUController] = {}

    @staticmethod
    def _to_numpy(arr: Any) -> Tuple[np.ndarray, bool, Any, Any]:
        is_torch = hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy")
        if is_torch:
            dev = arr.device
            dt = arr.dtype
            np_arr = arr.detach().float().cpu().numpy()
            return np_arr, True, dev, dt
        return np.asarray(arr, dtype=np.float64), False, None, np.asarray(arr).dtype

    @staticmethod
    def _from_numpy(np_arr: np.ndarray, is_torch: bool, dev: Any, dt: Any) -> Any:
        if is_torch:
            import torch

            return torch.from_numpy(np_arr).to(device=dev, dtype=dt)
        return np_arr.astype(dt if dt is not None else np.float64, copy=False)

    def _ensure_layer_grid(self, layer_idx: int, batch: int, n_kv_heads: int) -> List[List[ExactPartitionKVCache]]:
        if layer_idx not in self._layers:
            grid: List[List[ExactPartitionKVCache]] = []
            for b in range(batch):
                row: List[ExactPartitionKVCache] = []
                for h in range(n_kv_heads):
                    row.append(
                        ExactPartitionKVCache(
                            d=self.head_dim,
                            sink_len=self.sink_len,
                            block_size=self.block_size,
                            window_blocks=self.window_blocks,
                            top_k_blocks=self.top_k_blocks,
                            rope_base=self.rope_base,
                            quant_kv_bits=self.quant_kv_bits,
                            rope_dims=self.rope_dims,
                        )
                    )
                    if self.use_dual_lru:
                        self._lrus[(layer_idx, b, h)] = PrimalDualLRUController(
                            capacity_blocks=max(8, 2 * self.top_k_blocks)
                        )
                grid.append(row)
            self._layers[layer_idx] = grid
        return self._layers[layer_idx]

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any]:
        """Append pre-RoPE ``key_states, value_states`` of shape ``(B, H_kv, S_new, D)`` to ``layer_idx``."""
        _ = cache_kwargs
        k_np, is_torch, dev, dt = self._to_numpy(key_states)
        v_np, _, _, _ = self._to_numpy(value_states)
        if k_np.ndim != 4 or v_np.shape != k_np.shape or k_np.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected matching 4D (B, H_kv, S, {self.head_dim}) states, got {k_np.shape} vs {v_np.shape}"
            )
        B, H_kv, _S_new, _D = k_np.shape
        grid = self._ensure_layer_grid(int(layer_idx), B, H_kv)
        for b in range(B):
            for h in range(H_kv):
                grid[b][h].append_pre_rope(k_np[b, h], v_np[b, h])
        return (
            self._from_numpy(k_np, is_torch, dev, dt),
            self._from_numpy(v_np, is_torch, dev, dt),
        )

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        idx = 0 if layer_idx is None else int(layer_idx)
        if idx not in self._layers or not self._layers[idx] or not self._layers[idx][0]:
            return 0
        return self._layers[idx][0][0].seq_len

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: Optional[int] = 0) -> int:
        _ = new_seq_length
        return self.get_seq_length(layer_idx)

    def crop(self, max_length: int) -> None:
        for grid in self._layers.values():
            for row in grid:
                for kv in row:
                    kv.crop(max_length)

    def reset(self) -> None:
        self._layers.clear()
        self._lrus.clear()

    def __len__(self) -> int:
        return len(self._layers)

    def attend(
        self,
        query_states: Any,
        layer_idx: int,
        *,
        mode: BackgroundMode = "m_projection",
        anytime_kl_eps: Optional[float] = None,
        return_diagnostics: bool = False,
    ) -> Any:
        """Compute exact-partition decode attention for ``query_states (B, H_q, 1, D)`` or ``(B, H_q, D)``."""
        q_np, is_torch, dev, dt = self._to_numpy(query_states)
        has_seq_axis = q_np.ndim == 4
        if has_seq_axis:
            if q_np.shape[2] != 1:
                raise ValueError(f"Decode attend expects query seq_len == 1, got {q_np.shape}")
            q_3d = q_np[:, :, 0, :]
        elif q_np.ndim == 3:
            q_3d = q_np
        else:
            raise ValueError(f"Expected 3D or 4D query_states, got {q_np.shape}")

        if int(layer_idx) not in self._layers:
            raise KeyError(f"Layer {layer_idx} has not been populated via update().")
        grid = self._layers[int(layer_idx)]
        B, H_q, D = q_3d.shape
        H_kv = len(grid[0])
        if H_q % H_kv != 0:
            raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
        G = H_q // H_kv

        out_3d = np.empty((B, H_q, D), dtype=np.float64)
        diags: List[AttentionDiagnostics] = []
        for b in range(B):
            for h in range(H_kv):
                qg = q_3d[b, h * G : (h + 1) * G, :]
                kv = grid[b][h]
                if anytime_kl_eps is not None:
                    dg = kv.attend_anytime(qg, target_kl_eps=float(anytime_kl_eps), mode=mode)
                else:
                    lru = self._lrus.get((int(layer_idx), b, h))
                    dg = kv.attend(qg, mode=mode, lru_controller=lru)
                out_3d[b, h * G : (h + 1) * G, :] = dg.output
                diags.append(dg)

        out_np = out_3d[:, :, None, :] if has_seq_axis else out_3d
        out_ret = self._from_numpy(out_np, is_torch, dev, dt)
        if return_diagnostics:
            return out_ret, diags
        return out_ret
