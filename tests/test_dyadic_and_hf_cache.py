"""Isolated unit tests for ExactPartitionKVCache and HuggingFace-compatible HFExactPartitionCache."""

from __future__ import annotations

import math

import numpy as np
import pytest

from exact_partition_kv import (
    ChanBlockStats,
    ExactPartitionKVCache,
    HFExactPartitionCache,
    PrimalDualLRUController,
    exact_dense_rope_attention,
    gqa_shared_private_route,
    make_rope_thetas,
    xnor_popcount_scores,
)


def test_exact_partition_conservation_and_carry_tree_log_buckets() -> None:
    rng = np.random.default_rng(101)
    d = 64
    kv = ExactPartitionKVCache(d=d, sink_len=4, block_size=16, window_blocks=2, top_k_blocks=3, rope_dims=32)

    for step in range(1, 35):
        k_chunk = rng.standard_normal((16, d))
        v_chunk = rng.standard_normal((16, d))
        kv.append_pre_rope(k_chunk, v_chunk)
        q = rng.standard_normal((4, d))
        diag = kv.attend(q, mode="m_projection")

        # Disjoint union invariant: every historical token is counted once and only once
        assert diag.hot_count + diag.retrieved_count + diag.background_token_count == kv.seq_len
        assert diag.num_dyadic_buckets <= int(math.ceil(math.log2(max(kv.seq_len, 2)))) + 1


def test_shift_invariant_inverse_chan_excision_under_huge_dc_offset() -> None:
    rng = np.random.default_rng(102)
    d = 32
    thetas = make_rope_thetas(d, rope_dims=16)
    # Add a huge +1e5 DC offset that would destroy uncentered E[k^2] - E[k]^2 in FP32/FP64
    dc = np.full((1, d), 1.0e5, dtype=np.float64)
    ks_a = dc + 0.05 * rng.standard_normal((16, d))
    vs_a = rng.standard_normal((16, d))
    pos_a = np.arange(0, 16, dtype=np.float64)

    ks_b = dc + 0.05 * rng.standard_normal((16, d))
    vs_b = rng.standard_normal((16, d))
    pos_b = np.arange(16, 32, dtype=np.float64)

    st_a = ChanBlockStats.from_tokens(ks_a, vs_a, pos_a, thetas=thetas)
    st_b = ChanBlockStats.from_tokens(ks_b, vs_b, pos_b, thetas=thetas)
    merged = st_a.merge(st_b)
    excised = merged.excise(st_a)

    assert excised.count == 16
    np.testing.assert_allclose(excised.mean_k, st_b.mean_k, rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(excised.m2_k, st_b.m2_k, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(excised.sum_v, st_b.sum_v, rtol=1e-11, atol=1e-11)
    assert excised.mean_k_rot is not None and st_b.mean_k_rot is not None
    np.testing.assert_allclose(excised.mean_k_rot, st_b.mean_k_rot, rtol=1e-10, atol=1e-8)
    assert excised.radius_k_rot >= st_b.radius_k_rot - 1e-10


@pytest.mark.parametrize("rope_dims", [64, 32])
def test_im_sandwich_100pct_containment_and_m_projection_beats_sparse_drop(rope_dims: int) -> None:
    rng = np.random.default_rng(103 + rope_dims)
    T, d, G = 384, 64, 4
    # Structured clustered context with non-trivial background attention mass
    topic_centers = 0.8 * rng.standard_normal((6, d))
    topic_ids = rng.integers(0, 6, size=T)
    k0_seq = topic_centers[topic_ids] + 0.35 * rng.standard_normal((T, d))
    v_seq = topic_centers[topic_ids] + 0.25 * rng.standard_normal((T, d))

    kv = ExactPartitionKVCache(
        d=d,
        sink_len=4,
        block_size=16,
        window_blocks=2,
        top_k_blocks=3,
        rope_dims=rope_dims,
    )
    kv.append_pre_rope(k0_seq, v_seq)

    err_m_list = []
    err_drop_list = []
    logz_err_m = []
    logz_err_drop = []

    for _ in range(32):
        q0 = 0.6 * rng.standard_normal((G, d))
        ref_out, log_z_true = exact_dense_rope_attention(q0, k0_seq, v_seq, kv.thetas)

        diag_m = kv.attend(q0, mode="m_projection", compact_positions=False, use_quantized_u=False)
        diag_i = kv.attend(q0, mode="i_projection", compact_positions=False, use_quantized_u=False)
        diag_drop = kv.attend(q0, mode="sparse_drop", compact_positions=False, use_quantized_u=False)

        # 100% deterministic two-sided I/M-Sandwich containment: Z_I <= Z_true <= Z_UB
        assert diag_m.log_z_lower_i <= log_z_true + 1e-9
        assert log_z_true <= diag_m.log_z_upper_ub + 1e-9
        assert diag_i.log_z_lower_i == pytest.approx(diag_m.log_z_lower_i, abs=1e-12)
        # Sparse drop strictly underestimates Z_true because background tokens are discarded
        assert diag_drop.log_z_lower_i < log_z_true

        err_m_list.append(float(np.mean(np.linalg.norm(diag_m.output - ref_out, axis=-1))))
        err_drop_list.append(float(np.mean(np.linalg.norm(diag_drop.output - ref_out, axis=-1))))
        assert diag_m.log_z_lower_i <= diag_m.log_z_est + 1e-9
        assert diag_m.log_z_est <= diag_m.log_z_upper_ub + 1e-9
        logz_err_drop.append(abs(diag_drop.log_z_est - log_z_true))
        logz_err_m.append(abs(diag_m.log_z_est - log_z_true))

    assert float(np.mean(err_m_list)) < float(np.mean(err_drop_list))
    assert float(np.mean(logz_err_m)) < float(np.mean(logz_err_drop))

    # Anytime branch-and-bound drill-down monotonically tightens certificate and meets target KL tolerance
    q_any = 0.6 * rng.standard_normal((G, d))
    diag_init = kv.attend(q_any, mode="m_projection", explicit_selected_blocks=[0])
    diag_any = kv.attend_anytime(q_any, target_kl_eps=0.05, min_k_blocks=1, max_k_blocks=24)
    assert diag_any.im_kl_bound < diag_init.im_kl_bound
    assert diag_any.im_kl_bound <= 0.05 + 1e-9


def test_gqa_shared_private_routing_and_primal_dual_lru_hysteresis() -> None:
    rng = np.random.default_rng(104)
    G, n_blk = 8, 32
    base = rng.standard_normal(n_blk)

    lru = PrimalDualLRUController(capacity_blocks=8, hysteresis_bonus=0.25, dual_lr=0.05, target_miss_rate=0.20)
    misses_with_lru = 0
    misses_stateless = 0
    prev_set: set[int] = set()

    for _ in range(40):
        # Temporal locality with mild score jitter that would thrash stateless argmax
        scores_gb = base[None, :] + 0.18 * rng.standard_normal((G, n_blk))
        per_h, union_lru, step_misses = gqa_shared_private_route(scores_gb, k_shared=4, k_private=1, lru_controller=lru)
        assert len(per_h) == G
        assert all(len(h_blks) == 5 for h_blks in per_h)
        assert len(union_lru) >= 5
        misses_with_lru += step_misses

        _, shared_raw, _ = gqa_shared_private_route(scores_gb, k_shared=4, k_private=0, lru_controller=None)
        cur_set = set(shared_raw)
        misses_stateless += len(cur_set - prev_set) if prev_set else len(cur_set)
        prev_set = cur_set

    assert misses_with_lru < misses_stateless

    # Also verify 1-bit XNOR+popcount angular estimator tracks exact inner product (theoretical arcsin floor ~ 2/pi)
    q_mat = rng.standard_normal((16, 64))
    k_mat = rng.standard_normal((48, 64))
    approx = xnor_popcount_scores(q_mat, k_mat, rope_dims=32)
    exact = q_mat @ k_mat.T
    corr = float(np.corrcoef(approx.ravel(), exact.ravel())[0, 1])
    assert corr > 0.58


def test_hf_exact_partition_cache_multilayer_dropin_numpy_and_torch() -> None:
    rng = np.random.default_rng(105)
    B, H_kv, H_q, D = 2, 2, 8, 64
    cache = HFExactPartitionCache(
        head_dim=D,
        sink_len=4,
        block_size=16,
        window_blocks=2,
        top_k_blocks=3,
        rope_dims=32,
        use_dual_lru=True,
    )
    assert cache.get_seq_length(0) == 0
    assert cache.get_max_cache_shape() is None

    # 1. NumPy prefill + multi-step decode across 3 layers
    for layer_idx in range(3):
        k_prefill = rng.standard_normal((B, H_kv, 96, D)).astype(np.float32)
        v_prefill = rng.standard_normal((B, H_kv, 96, D)).astype(np.float32)
        k_ret, v_ret = cache.update(k_prefill, v_prefill, layer_idx=layer_idx)
        assert k_ret.shape == k_prefill.shape and v_ret.shape == v_prefill.shape

    assert len(cache) == 3
    assert cache.get_seq_length(0) == 96
    assert cache.get_usable_length(1, layer_idx=2) == 96

    for _step in range(8):
        for layer_idx in range(3):
            k_step = rng.standard_normal((B, H_kv, 1, D)).astype(np.float32)
            v_step = rng.standard_normal((B, H_kv, 1, D)).astype(np.float32)
            cache.update(k_step, v_step, layer_idx=layer_idx)
            q_step = rng.standard_normal((B, H_q, 1, D)).astype(np.float32)
            out, diags = cache.attend(q_step, layer_idx=layer_idx, return_diagnostics=True)
            assert out.shape == (B, H_q, 1, D)
            assert out.dtype == np.float32
            assert all(dg.hot_count + dg.retrieved_count + dg.background_token_count == cache.get_seq_length(layer_idx) for dg in diags)

    assert cache.get_seq_length(1) == 104
    cache.crop(72)
    assert cache.get_seq_length(0) == 72
    assert cache.get_seq_length(2) == 72
    cache.reset()
    assert len(cache) == 0
    assert cache.get_seq_length(0) == 0

    # 2. PyTorch tensor compatibility (preserving torch.Tensor type, shape, and dtype)
    torch = pytest.importorskip("torch")
    k_t = torch.randn(B, H_kv, 80, D, dtype=torch.float32)
    v_t = torch.randn(B, H_kv, 80, D, dtype=torch.float32)
    k_out, v_out = cache.update(k_t, v_t, layer_idx=0)
    assert isinstance(k_out, torch.Tensor) and isinstance(v_out, torch.Tensor)
    assert cache.get_seq_length(0) == 80

    q_t = torch.randn(B, H_q, 1, D, dtype=torch.float32)
    attn_t = cache.attend(q_t, layer_idx=0, anytime_kl_eps=0.10)
    assert isinstance(attn_t, torch.Tensor)
    assert attn_t.shape == (B, H_q, 1, D)
    assert attn_t.dtype == torch.float32
