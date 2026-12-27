"""Isolated unit tests for CertifiedVocabSoftmax: 0% Top-1 error, 100% log Z sandwich,
0 false speculative accepts, and synchronized Apple Metal vs. NumPy bit-exact parity.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest

from exact_partition_kv import CertifiedVocabSoftmax
from exact_partition_kv.vocab_softmax import cleanup_compiled_vocab_metal_lib


@pytest.fixture(scope="module", autouse=True)
def _teardown_temp_metal_dylib() -> None:
    yield
    cleanup_compiled_vocab_metal_lib()


def _make_realistic_vocab_fixture(seed: int = 501, V: int = 4096, D: int = 128) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    inv_rt_d = 1.0 / np.sqrt(float(D))
    # Mixture of 64 semantic clusters at realistic LLM lm_head row scale (||w_v|| ~ 1.0-2.5) + rare outlier spikes
    n_clusters = 64
    centers = (1.1 * inv_rt_d) * rng.standard_normal((n_clusters, D))
    c_ids = rng.integers(0, n_clusters, size=V)
    W = centers[c_ids] + (0.45 * inv_rt_d) * rng.standard_normal((V, D))
    # Inject isolated rare outlier spike tokens (1-in-128) that naive page centroids miss without Cauchy-Schwarz envelopes
    outlier_idx = np.arange(7, V, 128)
    W[outlier_idx] += (2.2 * inv_rt_d) * rng.standard_normal((outlier_idx.size, D))
    bias = 0.20 * rng.standard_normal(V)
    return W, bias


def _exact_logsumexp(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    return (m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=-1))).astype(np.float64)


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_certified_top1_zero_argmax_error_and_torch_roundtrip(backend: str) -> None:
    W, bias = _make_realistic_vocab_fixture(seed=501, V=4096, D=128)
    engine = CertifiedVocabSoftmax.from_weight(
        W,
        bias,
        page_size=64,
        num_natural_clusters=64,
        subspace_rank=32,
        cov_rank=16,
        backend=backend,  # type: ignore[arg-type]
    )
    try:
        rng = np.random.default_rng(502)
        N = 256
        sub_coords = (2.1 / np.sqrt(32.0)) * rng.standard_normal((N, 32))
        h_realistic = sub_coords @ engine.P_sub.T + (0.35 / np.sqrt(128.0)) * rng.standard_normal((N, 128))
        h_realistic[:32] = (
            2.5 * W[np.arange(7, 7 + 32 * 128, 128)] + (0.15 / np.sqrt(128.0)) * rng.standard_normal((32, 128))
        )

        exact_logits = h_realistic @ W.T + bias[None, :]
        exact_top1 = np.argmax(exact_logits, axis=-1)
        exact_max_l = np.max(exact_logits, axis=-1)

        res = engine.certified_top1(h_realistic, init_tokens=32, fast_cap_tokens=256)
        np.testing.assert_array_equal(res.top1_ids, exact_top1)
        tol = (1e-11, 1e-10) if not engine.uses_metal else (1e-5, 1e-5)
        np.testing.assert_allclose(res.top1_logits, exact_max_l, rtol=tol[0], atol=tol[1])
        assert res.mean_row_fraction < 0.25

        # Adversarial pure isotropic white-noise queries: STILL strictly 0.0% argmax error
        h_iso = (2.0 / np.sqrt(128.0)) * rng.standard_normal((64, 128))
        res_iso = engine.certified_top1(h_iso, init_tokens=32, fast_cap_tokens=256)
        np.testing.assert_array_equal(res_iso.top1_ids, np.argmax(h_iso @ W.T + bias[None, :], axis=-1))

        # PyTorch input/output round-trip
        torch = pytest.importorskip("torch")
        h_t = torch.from_numpy(h_realistic[:16].astype(np.float32))
        res_t = engine.certified_top1(h_t, init_tokens=32)
        assert isinstance(res_t.top1_ids, torch.Tensor)
        assert isinstance(res_t.top1_logits, torch.Tensor)
        np.testing.assert_array_equal(
            res_t.top1_ids.numpy(),
            np.argmax(h_t.double().numpy() @ W.T + bias[None, :], axis=-1),
        )
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["numpy", "auto"])
@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.4])
def test_vocab_partition_100pct_im_sandwich_and_m_projection_accuracy(backend: str, temperature: float) -> None:
    W, bias = _make_realistic_vocab_fixture(seed=503, V=2048, D=96)
    engine = CertifiedVocabSoftmax.from_weight(
        W,
        bias,
        page_size=64,
        num_natural_clusters=32,
        subspace_rank=24,
        cov_rank=12,
        backend=backend,  # type: ignore[arg-type]
    )
    try:
        rng = np.random.default_rng(504)
        h = (2.2 / np.sqrt(96.0)) * rng.standard_normal((128, 96))
        exact_logits = (h @ W.T + bias[None, :]) / temperature
        log_z_true = _exact_logsumexp(exact_logits)

        res_m = engine.estimate_partition(h, top_k_pages=4, mode="m_projection", temperature=temperature)
        res_drop = engine.estimate_partition(h, top_k_pages=4, mode="sparse_drop", temperature=temperature)

        slack = 1e-4 if engine.uses_metal else 1e-9
        assert np.all(res_m.log_z_i_lb <= log_z_true + slack)
        assert np.all(log_z_true <= res_m.log_z_ub + slack)

        mae_m = float(np.mean(np.abs(res_m.log_z_est - log_z_true)))
        mae_drop = float(np.mean(np.abs(res_drop.log_z_est - log_z_true)))
        assert mae_m * 5.0 < mae_drop

        res_any = engine.estimate_partition(
            h[:24],
            top_k_pages=2,
            mode="anytime_im_sandwich",
            temperature=temperature,
            anytime_rel_tol=0.05,
        )
        assert np.all(res_any.rel_sandwich_gap <= 0.05 + slack)
        assert np.all(res_any.log_z_i_lb <= log_z_true[:24] + slack)
        assert np.all(log_z_true[:24] <= res_any.log_z_ub + slack)
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_lossless_speculative_draft_verification_zero_false_accepts(backend: str) -> None:
    W, bias = _make_realistic_vocab_fixture(seed=505, V=2048, D=96)
    engine = CertifiedVocabSoftmax.from_weight(
        W,
        bias,
        page_size=64,
        num_natural_clusters=32,
        subspace_rank=24,
        cov_rank=12,
        backend=backend,  # type: ignore[arg-type]
    )
    try:
        rng = np.random.default_rng(506)
        N = 320
        h = (2.2 / np.sqrt(96.0)) * rng.standard_normal((N, 96))
        exact_logits = h @ W.T + bias[None, :]
        log_z_true = _exact_logsumexp(exact_logits)
        exact_probs = np.exp(exact_logits - log_z_true[:, None])

        draft_ids = np.empty(N, dtype=np.int64)
        for i in range(N):
            ranked = np.argsort(-exact_logits[i])
            if i % 3 == 0:
                draft_ids[i] = int(ranked[0])
            elif i % 3 == 1:
                draft_ids[i] = int(ranked[rng.integers(5, 40)])
            else:
                draft_ids[i] = int(ranked[rng.integers(100, 800)])

        p_true = exact_probs[np.arange(N), draft_ids]
        q_draft = np.clip(p_true * rng.uniform(0.6, 2.2, size=N), 1e-9, 1.0)
        true_acc_prob = np.minimum(1.0, p_true / q_draft)
        u_draws = np.where(
            np.arange(N) % 2 == 0,
            np.clip(true_acc_prob + rng.uniform(-0.15, 0.15, size=N), 1e-6, 1.0 - 1e-6),
            rng.uniform(0.0, 1.0, size=N),
        )
        exact_accepted = u_draws <= true_acc_prob

        res_lossless = engine.verify_speculative_draft(
            h,
            draft_ids,
            q_draft,
            u_draws,
            init_pages=3,
            mode="anytime_im_sandwich",
            step_pages=4,
        )
        false_accepts = int(np.sum(res_lossless.accepted & (~exact_accepted)))
        false_rejects = int(np.sum((~res_lossless.accepted) & exact_accepted))
        assert false_accepts == 0
        assert false_rejects == 0
        assert res_lossless.mean_row_fraction < 0.70

        res_drop = engine.verify_speculative_draft(
            h,
            draft_ids,
            q_draft,
            u_draws,
            init_pages=3,
            mode="sparse_drop",
        )
        drop_false_accepts = int(np.sum(res_drop.accepted & (~exact_accepted)))
        assert drop_false_accepts > 0
    finally:
        engine.close()


@pytest.mark.parametrize("weight_dtype", ["bf16", "fp32"])
def test_synchronized_metal_vs_numpy_bit_exact_parity(weight_dtype: str) -> None:
    """Verify synchronized single-command-buffer Metal megakernel vs. NumPy bit-exact parity."""
    if sys.platform != "darwin":
        pytest.skip("Apple Silicon Metal megakernel parity test requires macOS (darwin).")

    W_raw, bias_raw = _make_realistic_vocab_fixture(seed=607, V=3072, D=128)
    eng_auto = CertifiedVocabSoftmax.from_weight(
        W_raw,
        bias_raw,
        page_size=64,
        num_natural_clusters=48,
        subspace_rank=32,
        cov_rank=16,
        backend="auto",
        weight_dtype=weight_dtype,  # type: ignore[arg-type]
    )
    if not eng_auto.uses_metal:
        eng_auto.close()
        pytest.skip("Apple Metal GPU or clang unavailable on this macOS runner.")

    eng_metal = CertifiedVocabSoftmax.from_weight(
        W_raw,
        bias_raw,
        page_size=64,
        num_natural_clusters=48,
        subspace_rank=32,
        cov_rank=16,
        backend="metal",
        weight_dtype=weight_dtype,  # type: ignore[arg-type]
    )
    eng_numpy = CertifiedVocabSoftmax.from_weight(
        W_raw,
        bias_raw,
        page_size=64,
        num_natural_clusters=48,
        subspace_rank=32,
        cov_rank=16,
        backend="numpy",
        weight_dtype=weight_dtype,  # type: ignore[arg-type]
    )

    try:
        assert eng_auto.uses_metal and eng_metal.uses_metal and (not eng_numpy.uses_metal)
        assert eng_metal.backend_name == "metal" and eng_numpy.backend_name == "numpy"
        assert eng_metal.allocated_bytes() > 0

        # Ensure runtime-compiled .dylib was unlinked immediately after dlopen (zero /tmp binary leftovers!)
        leftover_dylib = Path(tempfile.gettempdir()) / f"libexact_partition_vocab_metal_{os.getpid()}.dylib"
        assert not leftover_dylib.exists()

        # 1. Literal 0.0-ULP bit-identical parity on dyadic-rational inputs (where FP32 FMA has 0 product rounding)
        rng = np.random.default_rng(608)
        W_dyad = np.rint(W_raw[:512, :128] * 32.0) / 32.0
        b_dyad = np.rint(bias_raw[:512] * 32.0) / 32.0
        h_dyad = (np.rint(rng.standard_normal((16, 128)) * 16.0) / 16.0).astype(np.float32)

        em_dy = CertifiedVocabSoftmax.from_weight(
            W_dyad, b_dyad, page_size=32, num_natural_clusters=16, subspace_rank=16, cov_rank=8,
            backend="metal", weight_dtype=weight_dtype,  # type: ignore[arg-type]
        )
        en_dy = CertifiedVocabSoftmax.from_weight(
            W_dyad, b_dyad, page_size=32, num_natural_clusters=16, subspace_rank=16, cov_rank=8,
            backend="numpy", weight_dtype=weight_dtype,  # type: ignore[arg-type]
        )
        try:
            rm_dy = em_dy.certified_top1(h_dyad)
            rn_dy = en_dy.certified_top1(h_dyad)
            dm_ids, dm_lgs, _ = em_dy.dense_gemv(h_dyad)
            np.testing.assert_array_equal(rm_dy.top1_ids, rn_dy.top1_ids)
            np.testing.assert_array_equal(rm_dy.top1_ids, dm_ids)
            # Zero-ULP (0.0) bit-identical float32 logit agreement across Metal Sparse, Metal Dense, and NumPy!
            np.testing.assert_array_equal(rm_dy.top1_logits.astype(np.float32), dm_lgs.astype(np.float32))
            np.testing.assert_array_equal(rm_dy.top1_logits.astype(np.float32), rn_dy.top1_logits.astype(np.float32))
        finally:
            em_dy.close()
            en_dy.close()

        # 2. General continuous Gaussian + outlier queries across B = 1, 4, 8, 25 (tests >16 multi-batch chunking)
        for B in (1, 4, 8, 25):
            sub_c = (2.0 / np.sqrt(32.0)) * rng.standard_normal((B, 32))
            h_q = (sub_c @ eng_metal.P_sub.T + (0.30 / np.sqrt(128.0)) * rng.standard_normal((B, 128))).astype(np.float32)

            rm = eng_metal.certified_top1(h_q)
            rn = eng_numpy.certified_top1(h_q)
            dm_ids, dm_lgs, dm_lse = eng_metal.dense_gemv(h_q)
            dn_ids, dn_lgs, dn_lse = eng_numpy.dense_gemv(h_q)

            # Bit-exact Top-1 IDs across Metal Sparse, Metal Dense, NumPy Sparse, and NumPy Dense
            np.testing.assert_array_equal(rm.top1_ids, dm_ids)
            np.testing.assert_array_equal(rm.top1_ids, rn.top1_ids)
            np.testing.assert_array_equal(rm.top1_ids, dn_ids)
            # Bit-identical 0.0 float32 logit parity between Metal Sparse megakernel and Metal Dense GEMV
            np.testing.assert_array_equal(rm.top1_logits.astype(np.float32), dm_lgs.astype(np.float32))
            assert float(np.max(np.abs(rm.top1_logits - rn.top1_logits))) < 1e-5
            assert float(np.max(np.abs(dm_lse - dn_lse))) < 1e-4

            # Two-sided I/M-Sandwich containment & anytime gap parity
            pm = eng_metal.estimate_partition(h_q, top_k_pages=3, mode="anytime_im_sandwich", anytime_rel_tol=0.05)
            pn = eng_numpy.estimate_partition(h_q, top_k_pages=3, mode="anytime_im_sandwich", anytime_rel_tol=0.05)
            assert np.all(pm.log_z_i_lb <= dm_lse + 1e-4)
            assert np.all(dm_lse <= pm.log_z_ub + 1e-4)
            assert np.all(pm.rel_sandwich_gap <= 0.05 + 1e-4)
            assert float(np.max(np.abs(pm.log_z_m - pn.log_z_m))) < 2e-2

            # Bit-exact lossless speculative-draft verification parity between Metal and NumPy
            d_ids = rng.integers(0, 3072, size=B, dtype=np.int64)
            d_ids[0] = int(rm.top1_ids[0])
            p_true = np.exp(
                np.array(
                    [
                        float(eng_numpy._eval_flat_rows_np(
                            np.array([eng_numpy.vocab_to_page[d_ids[i]] * 64 + eng_numpy.vocab_to_slot[d_ids[i]]]),
                            h_q[i].astype(np.float64),
                        )[0])
                        for i in range(B)
                    ]
                )
                - dn_lse
            )
            q_draft = np.clip(p_true * rng.uniform(0.5, 2.0, size=B), 1e-6, 1.0)
            u_draws = rng.uniform(0.0, 1.0, size=B).astype(np.float32)
            # Avoid exact floating-point boundary ties within 1e-4 of p_true / q_draft
            true_alpha = np.minimum(1.0, p_true / q_draft)
            near_tie = np.abs(u_draws - true_alpha) < 5e-4
            u_draws = np.where(near_tie, np.clip(true_alpha + 0.02, 0.0, 0.99), u_draws).astype(np.float32)

            sm = eng_metal.verify_speculative_draft(h_q, d_ids, q_draft, u_draws, init_pages=3, mode="anytime_im_sandwich")
            sn = eng_numpy.verify_speculative_draft(h_q, d_ids, q_draft, u_draws, init_pages=3, mode="anytime_im_sandwich")
            np.testing.assert_array_equal(sm.accepted, sn.accepted)
            np.testing.assert_array_equal(sm.accepted, u_draws <= true_alpha)
            assert float(np.max(np.abs(sm.draft_logits - sn.draft_logits))) < 1e-5

        # 3. Direct PyTorch torch.bfloat16 weight + consume_weight=True streaming check
        torch = pytest.importorskip("torch")
        W_t_bf16 = torch.from_numpy(W_raw.astype(np.float32)).to(torch.bfloat16)
        eng_t = CertifiedVocabSoftmax.from_weight(
            W_t_bf16,
            page_size=64,
            num_natural_clusters=48,
            subspace_rank=32,
            cov_rank=16,
            backend="metal",
            consume_weight=True,
        )
        try:
            assert eng_t.uses_metal and eng_t.weight_dtype_name == "bf16"
            assert W_t_bf16.untyped_storage().nbytes() == 0
            hq_t = torch.from_numpy(rng.standard_normal((8, 128)).astype(np.float32))
            rt = eng_t.certified_top1(hq_t)
            dt_ids, dt_lgs, _ = eng_t.dense_gemv(hq_t)
            assert torch.equal(rt.top1_ids, dt_ids)
            assert torch.equal(rt.top1_logits, dt_lgs)
        finally:
            eng_t.close()
    finally:
        eng_auto.close()
        eng_metal.close()
        eng_numpy.close()
