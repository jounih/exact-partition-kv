"""Isolated unit tests for AlgebraicE8KVCache, ComplexLinearRoPEHadamard, and C99 NEON vs. NumPy LUT parity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from exact_partition_kv import (
    AlgebraicE8KVCache,
    AlgebraicE8VectorArchive,
    ComplexLinearRoPEHadamard,
    E8LutBackend,
    TwoAxisE8VectorArchive,
    apply_rope,
    build_e8_codebook_256x8_numpy,
    cleanup_compiled_e8_lib,
    make_rope_thetas,
)


@pytest.fixture(scope="module", autouse=True)
def _teardown_temp_c99_dylib() -> None:
    yield
    cleanup_compiled_e8_lib()


def test_complex_linear_rope_hadamard_so_d_and_zero_band_leakage() -> None:
    head_dim, rot_dim, block_size = 128, 64, 16
    thetas = make_rope_thetas(head_dim, rope_dims=rot_dim)
    had = ComplexLinearRoPEHadamard(head_dim, rot_dim, thetas, block_size=block_size, seed=2029)

    # Orthogonal and special orthogonal (det = +1 in SO(d))
    np.testing.assert_allclose(had.U.T @ had.U, np.eye(head_dim), atol=1e-12)
    sign, logabsdet = np.linalg.slogdet(had.U)
    assert sign == pytest.approx(1.0, abs=1e-12)
    assert logabsdet == pytest.approx(0.0, abs=1e-12)

    # Zero NoPE / RoPE mixing and zero UV / IR Pi_B projector leakage
    low_planes = (thetas[: rot_dim // 2] * float(block_size - 1)) < (0.5 * math.pi)
    pi_b_diag = np.concatenate([np.repeat(low_planes.astype(np.float64), 2), np.zeros(head_dim - rot_dim)])
    P_B = np.diag(pi_b_diag)
    P_nope = np.diag(np.concatenate([np.zeros(rot_dim), np.ones(head_dim - rot_dim)]))
    assert float(np.linalg.norm(had.U @ P_B - P_B @ had.U)) < 1e-12
    assert float(np.linalg.norm(had.U @ P_nope - P_nope @ had.U)) < 1e-12

    # Exact all-position RoPE commutation when exact_all_pos_commutation=True
    had_exact = ComplexLinearRoPEHadamard(
        head_dim, rot_dim, thetas, block_size=block_size, exact_all_pos_commutation=True, seed=2029
    )
    rng = np.random.default_rng(201)
    x = rng.standard_normal((17, head_dim))
    pos = np.arange(17, dtype=np.float64) * 37.0
    lhs = had_exact.forward(apply_rope(x, pos, thetas))
    rhs = apply_rope(had_exact.forward(x), pos, thetas)
    np.testing.assert_allclose(lhs, rhs, atol=1e-13)


@pytest.mark.parametrize(
    ("head_dim", "rot_dim", "min_1shell", "min_two_axis", "min_2shell"),
    [
        (256, 64, 15.4, 12.2, 7.7),
        (128, 128, 15.0, 12.0, 7.5),
    ],
)
def test_physical_byte_compression_ratios_and_shell_monotonicity(
    head_dim: int,
    rot_dim: int,
    min_1shell: float,
    min_two_axis: float,
    min_2shell: float,
) -> None:
    rng = np.random.default_rng(202 + head_dim)
    T = 8192
    # Realistic anisotropic + spiked key/value activations at 8K context
    latent = rng.standard_normal((T, 6)) @ rng.standard_normal((6, head_dim))
    k_mat = 0.6 * latent + 0.4 * rng.standard_normal((T, head_dim))
    v_mat = 0.5 * latent + 0.5 * rng.standard_normal((T, head_dim))

    kv_1 = AlgebraicE8KVCache(head_dim, rot_dim, mode="1shell", backend="auto")
    kv_ta = AlgebraicE8KVCache(head_dim, rot_dim, mode="two_axis", backend="auto")
    kv_2 = AlgebraicE8KVCache(head_dim, rot_dim, mode="2shell", backend="auto")

    kv_1.append(k_mat, v_mat)
    kv_ta.append(k_mat, v_mat)
    kv_2.append(k_mat, v_mat)

    assert kv_1.compression_ratio_vs_fp16() >= min_1shell
    assert kv_ta.compression_ratio_vs_fp16() >= min_two_axis
    assert kv_2.compression_ratio_vs_fp16() >= min_2shell

    assert kv_1._k_archive is not None and kv_ta._k_archive is not None and kv_2._k_archive is not None
    rec_1 = kv_1._k_archive.reconstruct(kv_1.hadamard, backend=kv_1.backend)
    rec_ta = kv_ta._k_archive.reconstruct(kv_ta.hadamard, backend=kv_ta.backend)
    rec_2 = kv_2._k_archive.reconstruct(kv_2.hadamard, backend=kv_2.backend)

    mse_1 = float(np.mean((rec_1 - k_mat) ** 2))
    mse_ta = float(np.mean((rec_ta - k_mat) ** 2))
    mse_2 = float(np.mean((rec_2 - k_mat) ** 2))
    assert mse_ta < mse_1
    assert mse_2 < mse_1


@pytest.mark.parametrize("G", [1, 4, 8])
def test_c99_neon_vs_numpy_lut_and_fp64_reference_parity_under_5e_6(G: int) -> None:
    """Verify < 5e-6 QK LUT & Value-histogram parity across C99 NEON, NumPy LUT, and FP64 reference."""
    c_eng = E8LutBackend("auto")
    if not c_eng.uses_c99:
        pytest.skip("C99 compiler unavailable on this runner; skipping C99 NEON parity check.")
    np_eng = E8LutBackend("numpy")
    assert not np_eng.uses_c99

    # 1. Exact 256x8 E8 codebook and 120-half-root query LUT parity
    np.testing.assert_array_equal(c_eng.codebook_256x8, build_e8_codebook_256x8_numpy())

    rng = np.random.default_rng(300 + G)
    T, d, rot_dim = 320, 128, 64
    thetas = make_rope_thetas(d, rope_dims=rot_dim)
    had = ComplexLinearRoPEHadamard(d, rot_dim, thetas, seed=2029)

    q_mat = (0.35 * rng.standard_normal((G, d))).astype(np.float64)
    q_rot = had.forward(q_mat).astype(np.float32)
    lut_c = c_eng.precompute_lut(q_rot)
    lut_np = np_eng.precompute_lut(q_rot)
    assert float(np.max(np.abs(lut_c - lut_np))) < 1e-6

    k_mat = 0.45 * rng.standard_normal((T, d)) + 0.25 * (rng.standard_normal((T, 4)) @ rng.standard_normal((4, d)))
    v_mat = 0.45 * rng.standard_normal((T, d))
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    # 2. 1-Shell E8 QK LUT parity (< 5e-6 vs NumPy AND vs FP64 q @ K_hat.T) + Value histogram parity
    arch_1_c = AlgebraicE8VectorArchive.compress(k_mat, had, n_shells=1, backend=c_eng)
    arch_1_np = AlgebraicE8VectorArchive.compress(k_mat, had, n_shells=1, backend=np_eng)
    np.testing.assert_array_equal(arch_1_c.codes1_u8, arch_1_np.codes1_u8)

    k_rec_1 = arch_1_c.reconstruct(had, backend=np_eng)
    ref_qk_1 = (q_mat @ k_rec_1.T) * inv_sqrt_d
    sc_1_c = arch_1_c.score_queries_lut(q_mat, had, backend=c_eng).astype(np.float64) * inv_sqrt_d
    sc_1_np = arch_1_c.score_queries_lut(q_mat, had, backend=np_eng).astype(np.float64) * inv_sqrt_d
    assert float(np.max(np.abs(sc_1_c - sc_1_np))) < 5e-6
    assert float(np.max(np.abs(sc_1_c - ref_qk_1))) < 5e-6
    assert float(np.max(np.abs(sc_1_np - ref_qk_1))) < 5e-6

    v_arch_1 = AlgebraicE8VectorArchive.compress(v_mat, had, n_shells=1, backend=c_eng)
    v_rec_1 = v_arch_1.reconstruct(had, backend=np_eng)
    logits = ref_qk_1 - np.max(ref_qk_1, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=1, keepdims=True)
    probs_f32_as_f64 = probs.astype(np.float32).astype(np.float64)
    ref_pv = probs_f32_as_f64 @ v_rec_1
    pv_c = v_arch_1.aggregate_values_lut(probs, had, backend=c_eng)
    pv_np = v_arch_1.aggregate_values_lut(probs, had, backend=np_eng)
    assert float(np.max(np.abs(pv_c - pv_np))) < 5e-6
    assert float(np.max(np.abs(pv_c - ref_pv))) < 5e-6

    # 3. 2-Shell E8 QK LUT parity (< 5e-6 vs NumPy AND vs FP64 q @ K_hat.T)
    arch_2_c = AlgebraicE8VectorArchive.compress(k_mat, had, n_shells=2, backend=c_eng)
    k_rec_2 = arch_2_c.reconstruct(had, backend=np_eng)
    ref_qk_2 = (q_mat @ k_rec_2.T) * inv_sqrt_d
    sc_2_c = arch_2_c.score_queries_lut(q_mat, had, backend=c_eng).astype(np.float64) * inv_sqrt_d
    sc_2_np = arch_2_c.score_queries_lut(q_mat, had, backend=np_eng).astype(np.float64) * inv_sqrt_d
    assert float(np.max(np.abs(sc_2_c - sc_2_np))) < 5e-6
    assert float(np.max(np.abs(sc_2_c - ref_qk_2))) < 5e-6

    # 4. Two-Axis (INT8 Spine + 1-Shell E8) QK LUT parity (< 5e-6 vs NumPy AND vs FP64 q @ K_hat.T)
    arch_ta_c = TwoAxisE8VectorArchive.compress(k_mat, had, rank=6, backend=c_eng)
    k_rec_ta = arch_ta_c.reconstruct(had, backend=np_eng)
    ref_qk_ta = (q_mat @ k_rec_ta.T) * inv_sqrt_d
    sc_ta_c = arch_ta_c.score_queries_lut(q_mat, had, backend=c_eng).astype(np.float64) * inv_sqrt_d
    sc_ta_np = arch_ta_c.score_queries_lut(q_mat, had, backend=np_eng).astype(np.float64) * inv_sqrt_d
    assert float(np.max(np.abs(sc_ta_c - sc_ta_np))) < 5e-6
    assert float(np.max(np.abs(sc_ta_c - ref_qk_ta))) < 5e-6


@pytest.mark.parametrize("mode", ["1shell", "2shell", "two_axis"])
def test_algebraic_e8_kv_cache_streaming_append_and_attend(mode: str) -> None:
    rng = np.random.default_rng(401)
    d, rot_dim = 128, 64
    kv = AlgebraicE8KVCache(d, rot_dim, mode=mode, backend="auto")  # type: ignore[arg-type]
    kv.append(rng.standard_normal((128, d)), rng.standard_normal((128, d)), apply_post_rope=True)
    kv.append(rng.standard_normal((64, d)), rng.standard_normal((64, d)), apply_post_rope=True)
    assert kv.seq_len == 192
    assert kv.packed_bytes() > 0

    q = rng.standard_normal((4, d))
    out = kv.attend(q, apply_query_rope=True)
    assert out.shape == (4, d)
    assert np.all(np.isfinite(out))
