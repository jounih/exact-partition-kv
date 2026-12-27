"""Certified Exact-Partition Large-Vocabulary Output Softmax & Lossless Speculative Verification
with Optional Auto-Compiled Native Single-Command-Buffer Apple Silicon Metal Megakernel Backend.

MIT License — Copyright (c) 2026 Jouni Helminen.

Provides:
  1. ``certified_top1``: Page-partitioned rank-``r`` sketch + 3-band Pythagorean Cauchy-Schwarz
     pruning guaranteeing ``0.0%`` argmax error across all inputs while reading only a small
     fraction of ``[V, D]`` output projection rows.
  2. ``estimate_partition``: Exact disjoint vocabulary partition ``{0..V-1} = V_U sqcup bigsqcup_{c notin U} C_c``
     with two-sided I/M-Sandwich bounds ``log_z_i_lb <= log_z_true <= log_z_ub`` and right-truncated
     Normal / variance-clamped Bennett M-projection.
  3. ``verify_speculative_draft``: Anytime speculative-draft verification (``u <= min(1, p(x)/q(x))``)
     using Inverse-Chan ``diamond^{-1}`` single-token cold-page excision for ``100.0%`` bit-identical
     lossless acceptance/rejection (``0`` false accepts).

Backends:
  - ``backend="auto"`` (default): Automatically compiles and dispatches the single-command-buffer
    Apple Silicon Metal megakernel (``_csrc/exact_partition_vocab_metal.m``) on macOS when ``clang``
    and an Apple Metal GPU are available, falling back transparently to pure vectorized NumPy on
    Linux/CPU-only systems.
  - ``backend="metal"``: Explicitly requires the native Apple Metal megakernel.
  - ``backend="numpy"``: Pure vectorized CPU NumPy execution (zero GPU/compiler required).
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
import gc
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, List, Literal, Optional, Tuple

import numpy as np

VocabPartitionMode = Literal[
    "sparse_drop",
    "i_projection",
    "m_projection",
    "anytime_im_sandwich",
]
VocabBackend = Literal["auto", "metal", "numpy"]
VocabWeightDtype = Literal["auto", "bf16", "fp32", "fp64"]

_MODE_TO_ID = {
    "sparse_drop": 0,
    "i_projection": 1,
    "m_projection": 2,
    "anytime_im_sandwich": 3,
}

_CSRC_METAL_PATH = Path(__file__).resolve().parent / "_csrc" / "exact_partition_vocab_metal.m"
_COMPILED_METAL_PATH: Optional[Path] = None
_ACTIVE_METAL_LIB: Optional["_MetalVocabLibrary"] = None
_METAL_PROBE_FAILED: bool = False

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_LOG_2PI_HALF = 0.5 * math.log(2.0 * math.pi)
_ERFC_VEC = np.vectorize(math.erfc, otypes=[np.float64])


def f32_to_bf16_bits(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Round-to-nearest-even IEEE-754 ``float32 -> uint16`` BF16 bits and reconstructed ``float32``."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = np.where(
        is_nan,
        (u32 >> np.uint32(16)) | np.uint32(0x0040),
        (u32 + rounding) >> np.uint32(16),
    ).astype(np.uint16)
    u16 = np.ascontiguousarray(u16)
    rec_f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return u16, rec_f32


def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    """Reconstruct ``float32`` array from physical ``uint16`` IEEE BF16 bits."""
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _log_ndtr_np(z: np.ndarray) -> np.ndarray:
    """Accurate overflow-safe ``log Phi(z)`` in pure NumPy (zero SciPy dependency)."""
    zf = np.asarray(z, dtype=np.float64)
    z_hi = np.maximum(zf, -3.5)
    phi_hi = np.maximum(0.5 * _ERFC_VEC(-z_hi * _INV_SQRT2), 1e-300)
    log_hi = np.log(phi_hi)

    a = np.maximum(-zf, 3.5)
    a2 = a * a
    cf_num = a * (((((a2 + 55.0) * a2 + 990.0) * a2 + 6930.0) * a2 + 17325.0) * a2 + 10395.0)
    cf_den = ((((a2 + 54.0) * a2 + 938.0) * a2 + 6090.0) * a2 + 12645.0) * a2 + 3840.0
    log_lo = -0.5 * a2 - _LOG_2PI_HALF - np.log(cf_num / cf_den)
    return np.where(zf >= -3.5, log_hi, log_lo)


def _logsumexp_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = np.max(x, axis=axis, keepdims=True)
    safe_m = np.where(np.isfinite(xm), xm, 0.0)
    s = np.sum(np.exp(np.where(np.isfinite(x), x - safe_m, -np.inf)), axis=axis, keepdims=True)
    out = np.where(s > 0.0, safe_m + np.log(np.maximum(s, 1e-300)), -np.inf)
    return np.squeeze(out, axis=axis)


def bennett_bounded_variance_cgf(var_ub: np.ndarray, bound_b: np.ndarray) -> np.ndarray:
    """Rigorous Bennett upper bound on ``log E[exp(X)]`` for ``E[X]=0, |X| <= b, Var(X) <= var_ub``."""
    b_pos = np.maximum(np.asarray(bound_b, dtype=np.float64), 0.0)
    b2 = b_pos * b_pos
    s2 = np.minimum(np.maximum(np.asarray(var_ub, dtype=np.float64), 0.0), b2)
    denom = np.maximum(b2 + s2, 1e-24)
    safe_b = np.maximum(b_pos, 1e-12)
    w1 = np.maximum(b2 / denom, 1e-300)
    w2 = np.maximum(s2 / denom, 1e-300)
    t1 = np.log(w1) - (s2 / safe_b)
    t2 = np.log(w2) + b_pos
    psi = np.where(s2 <= 1e-18, 0.0, np.logaddexp(t1, t2))
    return np.where(b_pos > 1e-9, np.maximum(psi, 0.0), 0.0)


def right_truncated_normal_cgf(
    var_est: np.ndarray,
    bound_b: np.ndarray,
    *,
    bennett_cap: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Right-truncated Normal CGF ``log E[exp(X) | X <= b]`` capped by Bennett."""
    v = np.maximum(np.asarray(var_est, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(bound_b, dtype=np.float64), 0.0)
    sigma = np.sqrt(v)
    safe_s = np.where(sigma > 1e-6, sigma, 1.0)
    z1 = (b - v) / safe_s
    z0 = b / safe_s
    raw = 0.5 * v + _log_ndtr_np(z1) - _log_ndtr_np(z0)
    psi = np.where((sigma > 1e-6) & (b > 1e-8), np.maximum(raw, 0.0), 0.0)
    psi = np.minimum(psi, b)
    if bennett_cap is not None:
        psi = np.minimum(psi, bennett_cap)
    return psi


class _MetalVocabLibrary:
    """Thin ``ctypes`` binding around auto-compiled ``_csrc/exact_partition_vocab_metal.m``."""

    def __init__(self, lib_path: Path) -> None:
        self.lib = ctypes.CDLL(str(lib_path))
        self._bind()

    def _bind(self) -> None:
        vp = ctypes.c_void_p
        u32 = ctypes.c_uint32
        u64 = ctypes.c_uint64
        f32 = ctypes.c_float

        self.lib.epv_metal_is_available.argtypes = []
        self.lib.epv_metal_is_available.restype = ctypes.c_int

        self.lib.epv_metal_create.argtypes = [
            u32, u32, u32, u32, u32, u32, u32, f32,
            vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ]
        self.lib.epv_metal_create.restype = vp

        self.lib.epv_metal_w_pages_ptr.argtypes = [vp]
        self.lib.epv_metal_w_pages_ptr.restype = vp

        self.lib.epv_metal_set_page_envelopes.argtypes = [vp, vp, vp, vp, vp]
        self.lib.epv_metal_set_page_envelopes.restype = None

        self.lib.epv_metal_allocated_bytes.argtypes = [vp]
        self.lib.epv_metal_allocated_bytes.restype = u64

        self.lib.epv_metal_destroy.argtypes = [vp]
        self.lib.epv_metal_destroy.restype = None

        self.lib.epv_metal_certified_top1.argtypes = [vp, vp, u32, vp, vp, vp]
        self.lib.epv_metal_certified_top1.restype = ctypes.c_int

        self.lib.epv_metal_estimate_partition.argtypes = [
            vp, vp, u32, u32, u32, f32, f32, u32, u32,
            vp, vp, vp, vp, vp, vp,
        ]
        self.lib.epv_metal_estimate_partition.restype = ctypes.c_int

        self.lib.epv_metal_verify_speculative.argtypes = [
            vp, vp, vp, vp, vp, u32, u32, u32, f32, u32,
            vp, vp, vp, vp, vp, vp, vp,
        ]
        self.lib.epv_metal_verify_speculative.restype = ctypes.c_int

        self.lib.epv_metal_dense_gemv.argtypes = [vp, vp, u32, f32, vp, vp, vp]
        self.lib.epv_metal_dense_gemv.restype = ctypes.c_int


def cleanup_compiled_vocab_metal_lib() -> None:
    """Remove any runtime-compiled temporary Metal shared library file."""
    global _COMPILED_METAL_PATH
    if _COMPILED_METAL_PATH is not None and _COMPILED_METAL_PATH.exists():
        try:
            _COMPILED_METAL_PATH.unlink()
        except OSError:
            pass
    _COMPILED_METAL_PATH = None


atexit.register(cleanup_compiled_vocab_metal_lib)


def _try_get_metal_lib(*, raise_on_error: bool = False) -> Optional[_MetalVocabLibrary]:
    global _ACTIVE_METAL_LIB, _COMPILED_METAL_PATH, _METAL_PROBE_FAILED
    if _ACTIVE_METAL_LIB is not None:
        return _ACTIVE_METAL_LIB
    if _METAL_PROBE_FAILED and not raise_on_error:
        return None
    if sys.platform != "darwin":
        _METAL_PROBE_FAILED = True
        if raise_on_error:
            raise RuntimeError("Native Apple Metal megakernel requires macOS (darwin).")
        return None
    compiler = shutil.which("clang")
    if compiler is None or not _CSRC_METAL_PATH.is_file():
        _METAL_PROBE_FAILED = True
        if raise_on_error:
            raise RuntimeError("clang or exact_partition_vocab_metal.m unavailable for backend='metal'.")
        return None

    out_path = Path(tempfile.gettempdir()) / f"libexact_partition_vocab_metal_{os.getpid()}.dylib"
    cmd = [
        compiler,
        "-O3",
        "-fobjc-arc",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        str(_CSRC_METAL_PATH),
        "-o",
        str(out_path),
        "-lm",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=45.0)
        if proc.returncode != 0 or proc.stderr.strip():
            raise RuntimeError(f"Metal compile failed (rc={proc.returncode}): {proc.stderr}")
        _COMPILED_METAL_PATH = out_path
        lib = _MetalVocabLibrary(out_path)
        # Unlink immediately after dlopen so zero .dylib artifacts remain in /tmp even on hard kill
        cleanup_compiled_vocab_metal_lib()
        if int(lib.lib.epv_metal_is_available()) != 1:
            raise RuntimeError("No default Apple Metal GPU device available.")
        _ACTIVE_METAL_LIB = lib
        return lib
    except Exception as exc:
        cleanup_compiled_vocab_metal_lib()
        _METAL_PROBE_FAILED = True
        if raise_on_error:
            raise RuntimeError(f"Failed to initialize Apple Metal backend: {exc}") from exc
        return None


def _ptr(arr: np.ndarray) -> ctypes.c_void_p:
    return arr.ctypes.data_as(ctypes.c_void_p)


class _WeightSource:
    """Zero-bloat chunked weight reader supporting NumPy arrays and BF16/FP16/FP32/FP64 PyTorch tensors."""

    def __init__(self, weight: Any) -> None:
        self._raw = weight
        self.is_torch = hasattr(weight, "detach") and hasattr(weight, "cpu")
        self.is_input_bf16 = False
        self.is_input_fp16 = False
        self.is_input_fp32 = False
        self._bf16_u16: Optional[np.ndarray] = None
        self._np_arr: Optional[np.ndarray] = None
        self._owner_bytearray: Optional[bytearray] = None
        self._pread_fd: Optional[int] = None
        self._pread_file: Optional[io.FileIO] = None
        self._io_buf: Optional[bytearray] = None

        if isinstance(weight, tuple) and len(weight) == 3 and isinstance(weight[0], int):
            fd_val, v_sz, d_sz = weight
            self.is_torch = False
            self.is_input_bf16 = True
            self.shape = (int(v_sz), int(d_sz))
            self._raw_torch = None
            self._pread_fd = int(fd_val)
            self._pread_file = io.FileIO(int(fd_val), mode="rb", closefd=False)
        elif isinstance(weight, tuple) and len(weight) == 3 and isinstance(weight[0], bytearray):
            raw_ba, v_sz, d_sz = weight
            self.is_torch = False
            self.is_input_bf16 = True
            self.shape = (int(v_sz), int(d_sz))
            self._raw_torch = None
            self._owner_bytearray = raw_ba
            self._bf16_u16 = np.frombuffer(raw_ba, dtype=np.uint16).reshape(self.shape)
        elif self.is_torch:
            import torch

            w_cpu = weight.detach().cpu()
            if w_cpu.ndim != 2:
                raise ValueError(f"Expected 2D weight (V, D), got {tuple(w_cpu.shape)}")
            self.shape = (int(w_cpu.shape[0]), int(w_cpu.shape[1]))
            if w_cpu.dtype == torch.bfloat16:
                self.is_input_bf16 = True
                self._raw_torch = w_cpu.contiguous()
            elif w_cpu.dtype == torch.float16:
                self.is_input_fp16 = True
                self._raw_torch = w_cpu.contiguous()
            elif w_cpu.dtype == torch.float32:
                self.is_input_fp32 = True
                self._raw_torch = w_cpu.contiguous()
            else:
                self._raw_torch = w_cpu.to(torch.float64).contiguous()
        else:
            arr = np.asarray(weight)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D weight (V, D), got {arr.shape}")
            self.shape = (int(arr.shape[0]), int(arr.shape[1]))
            self._raw_torch = None
            if arr.dtype == np.uint16:
                self.is_input_bf16 = True
                self._bf16_u16 = np.ascontiguousarray(arr)
            elif arr.dtype == np.float16:
                self.is_input_fp16 = True
                self._np_arr = np.ascontiguousarray(arr)
            elif arr.dtype == np.float32:
                self.is_input_fp32 = True
                self._np_arr = np.ascontiguousarray(arr)
            else:
                self._np_arr = np.ascontiguousarray(arr, dtype=np.float64)

    def _torch_slice_to_u16_or_np(self, idx: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        import torch

        assert self._raw_torch is not None
        if isinstance(idx, slice):
            sub_t = self._raw_torch[idx]
        else:
            idx_t = torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64))
            sub_t = self._raw_torch.index_select(0, idx_t)
        if self.is_input_bf16:
            return sub_t.contiguous().clone().view(torch.uint16).numpy(), None
        return None, sub_t.contiguous().clone().numpy()

    def _pread_bf16_u16(self, idx: Any) -> np.ndarray:
        assert self._pread_fd is not None
        V, D = self.shape
        row_bytes = D * 2
        if isinstance(idx, slice):
            start, stop, step = idx.indices(V)
            if step == 1:
                cnt = max(0, stop - start)
                if cnt == 0:
                    return np.empty((0, D), dtype=np.uint16)
                want = cnt * row_bytes
                if self._io_buf is None or len(self._io_buf) < want:
                    self._io_buf = bytearray(want)
                assert self._pread_file is not None
                os.lseek(self._pread_fd, start * row_bytes, os.SEEK_SET)
                mv = memoryview(self._io_buf)[:want]
                got = 0
                while got < want:
                    r = self._pread_file.readinto(mv[got:])
                    if not r:
                        raise EOFError(
                            f"Unexpected EOF reading BF16 weight fd at byte {start * row_bytes + got}/{V * row_bytes}"
                        )
                    got += int(r)
                return np.frombuffer(mv, dtype=np.uint16).reshape(cnt, D)
            idx_arr = np.arange(start, stop, step, dtype=np.int64)
        else:
            idx_arr = np.asarray(idx, dtype=np.int64).reshape(-1)
        if idx_arr.size == 0:
            return np.empty((0, D), dtype=np.uint16)
        out = np.empty((idx_arr.size, D), dtype=np.uint16)
        for out_i, rid in enumerate(idx_arr.tolist()):
            raw = os.pread(self._pread_fd, row_bytes, int(rid) * row_bytes)
            out[out_i] = np.frombuffer(raw, dtype=np.uint16)
        return out

    def rows_as_target_f64(self, idx: Any, target_dtype: str) -> np.ndarray:
        """Fetch rows ``idx`` quantized to ``target_dtype`` ('bf16'|'fp32'|'fp64') and returned as ``float64``."""
        if self._pread_fd is not None:
            return bf16_bits_to_f32(self._pread_bf16_u16(idx)).astype(np.float64)
        if self._raw_torch is not None:
            u16_t, np_t = self._torch_slice_to_u16_or_np(idx)
            if u16_t is not None:
                return bf16_bits_to_f32(u16_t).astype(np.float64)
            assert np_t is not None
            if target_dtype == "bf16":
                _, rec_f32 = f32_to_bf16_bits(np_t.astype(np.float32, copy=False))
                return rec_f32.astype(np.float64)
            if target_dtype == "fp32":
                return np_t.astype(np.float32, copy=False).astype(np.float64)
            return np_t.astype(np.float64, copy=False)
        if self._bf16_u16 is not None:
            f32 = bf16_bits_to_f32(self._bf16_u16[idx])
            return f32.astype(np.float64)
        assert self._np_arr is not None
        sub = self._np_arr[idx]
        if target_dtype == "bf16":
            _, rec_f32 = f32_to_bf16_bits(sub.astype(np.float32, copy=False))
            return rec_f32.astype(np.float64)
        if target_dtype == "fp32":
            return sub.astype(np.float32, copy=False).astype(np.float64)
        return sub.astype(np.float64, copy=False)

    def rows_as_bf16_u16(self, idx: Any) -> np.ndarray:
        if self._pread_fd is not None:
            return self._pread_bf16_u16(idx)
        if self._raw_torch is not None:
            u16_t, np_t = self._torch_slice_to_u16_or_np(idx)
            if u16_t is not None:
                return u16_t
            assert np_t is not None
            u16, _ = f32_to_bf16_bits(np_t.astype(np.float32, copy=False))
            return u16
        if self._bf16_u16 is not None:
            return np.ascontiguousarray(self._bf16_u16[idx], dtype=np.uint16)
        assert self._np_arr is not None
        u16, _ = f32_to_bf16_bits(self._np_arr[idx].astype(np.float32, copy=False))
        return u16

    def rows_as_f32(self, idx: Any) -> np.ndarray:
        if self._pread_fd is not None:
            return bf16_bits_to_f32(self._pread_bf16_u16(idx))
        if self._raw_torch is not None:
            u16_t, np_t = self._torch_slice_to_u16_or_np(idx)
            if u16_t is not None:
                return bf16_bits_to_f32(u16_t)
            assert np_t is not None
            return np.ascontiguousarray(np_t, dtype=np.float32)
        if self._bf16_u16 is not None:
            return bf16_bits_to_f32(self._bf16_u16[idx])
        assert self._np_arr is not None
        return np.ascontiguousarray(self._np_arr[idx], dtype=np.float32)

    def release_storage_if_consumed(self) -> None:
        self._bf16_u16 = None
        self._np_arr = None
        if self._pread_file is not None:
            try:
                self._pread_file.close()
            except OSError:
                pass
            self._pread_file = None
        if self._io_buf is not None:
            self._io_buf.clear()
            self._io_buf = None
        if self._pread_fd is not None:
            try:
                os.close(self._pread_fd)
            except OSError:
                pass
            self._pread_fd = None
        if self._owner_bytearray is not None:
            self._owner_bytearray.clear()
            self._owner_bytearray = None
        if self._raw_torch is not None:
            try:
                self._raw_torch.untyped_storage().resize_(0)
            except Exception:
                pass
            self._raw_torch = None
        if self.is_torch and hasattr(self._raw, "untyped_storage"):
            try:
                self._raw.untyped_storage().resize_(0)
            except Exception:
                pass
        self._raw = None


def _dot_rows_simd32_f32(w_rows_f32: np.ndarray, h_scaled_f32: np.ndarray) -> np.ndarray:
    """Exact 32-lane ``simdgroup`` ``float32`` dot-product accumulator matching Metal ``dot_row_simd32``."""
    M, D = w_rows_f32.shape
    prod = np.asarray(w_rows_f32, dtype=np.float32) * np.asarray(h_scaled_f32, dtype=np.float32)[None, :]
    lanes = np.zeros((M, 32), dtype=np.float32)
    if (D & 7) == 0:
        n_u4 = D >> 3
        p8 = prod.reshape(M, n_u4, 8)
        for base in range(0, n_u4, 32):
            cnt = min(32, n_u4 - base)
            blk = p8[:, base : base + cnt, :]
            acc = lanes[:, :cnt].copy()
            for k in range(8):
                acc = (acc + blk[:, :, k]).astype(np.float32)
            lanes[:, :cnt] = acc
    else:
        for base in range(0, D, 32):
            cnt = min(32, D - base)
            lanes[:, :cnt] = (lanes[:, :cnt] + prod[:, base : base + cnt]).astype(np.float32)

    # Pairwise 32 -> 16 -> 8 -> 4 -> 2 -> 1 float32 tree reduction
    cur = lanes
    while cur.shape[1] > 1:
        cur = (cur[:, 0::2] + cur[:, 1::2]).astype(np.float32)
    return cur[:, 0]


@dataclass
class CertifiedTop1Result:
    """Output of ``CertifiedVocabSoftmax.certified_top1``."""

    top1_ids: Any
    top1_logits: Any
    per_token_rows_read: Any
    mean_row_fraction: float
    fastpath_certified_rate: float


@dataclass
class PartitionEstimateResult:
    """Output of ``CertifiedVocabSoftmax.estimate_partition``."""

    log_z_est: Any
    log_z_i_lb: Any
    log_z_ub: Any
    log_z_m: Any
    per_token_rows_read: Any
    mean_row_fraction: float
    rel_sandwich_gap: Any


@dataclass
class SpeculativeVerifyResult:
    """Output of ``CertifiedVocabSoftmax.verify_speculative_draft``."""

    accepted: Any
    accept_prob_est: Any
    accept_prob_lb: Any
    accept_prob_ub: Any
    draft_logits: Any
    per_token_rows_read: Any
    mean_row_fraction: float
    decided_without_drilldown_rate: float


class CertifiedVocabSoftmax:
    """Certified Exact-Partition I/M-Sandwich engine for large-vocabulary output projections."""

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_dim: int,
        page_size: int,
        num_pages: int,
        subspace_rank: int,
        cov_rank: int,
        P_sub: np.ndarray,
        W_pages: np.ndarray,
        bias_pages: Optional[np.ndarray],
        Z_pages_raw: np.ndarray,
        sketch_is_bf16: bool,
        weight_dtype_name: Literal["bf16", "fp32", "fp64"],
        eta_pages: np.ndarray,
        rho_pages: np.ndarray,
        wnorm_pages: np.ndarray,
        page_to_vocab: np.ndarray,
        vocab_to_page: np.ndarray,
        vocab_to_slot: np.ndarray,
        page_counts: np.ndarray,
        page_centroids: np.ndarray,
        page_bias_mean: np.ndarray,
        page_bias_max_dev: np.ndarray,
        page_full_radii: np.ndarray,
        page_two_radii: np.ndarray,
        page_band_radii: np.ndarray,
        page_max_wnorm: np.ndarray,
        page_cov_par: np.ndarray,
        page_band_var_mean: np.ndarray,
        page_tail_sqrt_eigmax: np.ndarray,
        ieee_eps: float,
        metal_lib: Optional[_MetalVocabLibrary] = None,
        metal_handle: Optional[int] = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.page_size = int(page_size)
        self.num_pages = int(num_pages)
        self.subspace_rank = int(subspace_rank)
        self.cov_rank = int(cov_rank)
        self.P_sub = P_sub
        self.W_pages = W_pages
        self.bias_pages = bias_pages
        self._sketch_is_bf16 = bool(sketch_is_bf16)
        self.weight_dtype_name: Literal["bf16", "fp32", "fp64"] = weight_dtype_name
        self.Z_pages_f16 = Z_pages_raw
        if self._sketch_is_bf16:
            self.Z_pages_f64: Optional[np.ndarray] = None if metal_handle is not None else bf16_bits_to_f32(Z_pages_raw).astype(np.float64)
        else:
            self.Z_pages_f64 = Z_pages_raw.astype(np.float64)
        self.eta_pages = eta_pages
        self.rho_pages = rho_pages
        self.wnorm_pages = wnorm_pages
        self.page_to_vocab = page_to_vocab
        self.valid_slot_mask = page_to_vocab >= 0
        self.vocab_to_page = vocab_to_page
        self.vocab_to_slot = vocab_to_slot
        self.page_counts = page_counts
        self.page_log_counts = np.log(np.maximum(page_counts, 1.0))
        self.page_centroids = page_centroids
        self.page_bias_mean = page_bias_mean
        self.page_bias_max_dev = page_bias_max_dev
        self.page_full_radii = page_full_radii
        self.page_two_radii = page_two_radii
        self.page_band_radii = page_band_radii
        self.page_max_wnorm = page_max_wnorm
        self.page_cov_par = page_cov_par
        self.page_band_var_mean = page_band_var_mean
        self.page_tail_sqrt_eigmax = page_tail_sqrt_eigmax
        self.ieee_eps = float(ieee_eps)
        self._metal_lib = metal_lib
        self._metal_handle: Optional[int] = int(metal_handle) if metal_handle is not None else None

    @property
    def uses_metal(self) -> bool:
        return self._metal_handle is not None and self._metal_lib is not None

    @property
    def backend_name(self) -> Literal["metal", "numpy"]:
        return "metal" if self.uses_metal else "numpy"

    def allocated_bytes(self) -> int:
        """Total persistent physical memory bytes occupied by paged weights, sketch, and envelopes."""
        if self.uses_metal:
            assert self._metal_lib is not None and self._metal_handle is not None
            return int(self._metal_lib.lib.epv_metal_allocated_bytes(ctypes.c_void_p(self._metal_handle)))
        total = (
            int(self.W_pages.nbytes)
            + int(self.Z_pages_f16.nbytes)
            + int(self.P_sub.nbytes)
            + int(self.eta_pages.nbytes)
            + int(self.rho_pages.nbytes)
            + int(self.wnorm_pages.nbytes)
            + int(self.page_to_vocab.nbytes)
            + int(self.page_centroids.nbytes)
            + int(self.page_cov_par.nbytes)
        )
        if self.bias_pages is not None:
            total += int(self.bias_pages.nbytes)
        return total

    def close(self) -> None:
        """Explicitly release any Unified-Memory Apple Metal GPU buffers."""
        if self._metal_handle is not None and self._metal_lib is not None:
            # Drop zero-copy NumPy view over Metal shared buffer before freeing MTLBuffer
            self.W_pages = np.empty((0,), dtype=self.W_pages.dtype)
            self._metal_lib.lib.epv_metal_destroy(ctypes.c_void_p(self._metal_handle))
            self._metal_handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _unpack_array(arr: Any) -> Tuple[np.ndarray, bool, Any]:
        is_torch = hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy")
        if is_torch:
            return arr.detach().double().cpu().numpy(), True, arr.device
        return np.asarray(arr, dtype=np.float64), False, None

    @staticmethod
    def _unpack_query_f32(arr: Any) -> Tuple[np.ndarray, bool, Any]:
        is_torch = hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy")
        if is_torch:
            t_cpu = arr.detach().float().cpu().contiguous()
            return t_cpu.numpy(), True, arr.device
        return np.ascontiguousarray(arr, dtype=np.float32), False, None

    @staticmethod
    def _pack_array(arr: np.ndarray, is_torch: bool, dev: Any, kind: str = "float") -> Any:
        if is_torch:
            import torch

            t = torch.from_numpy(arr)
            if kind == "int":
                return t.to(device=dev, dtype=torch.long)
            if kind == "bool":
                return t.to(device=dev, dtype=torch.bool)
            return t.to(device=dev, dtype=torch.float32)
        if kind == "int":
            return arr.astype(np.int64, copy=False)
        if kind == "bool":
            return arr.astype(bool, copy=False)
        return arr.astype(np.float64, copy=False)

    @classmethod
    def from_weight(
        cls,
        weight: Any,
        bias: Optional[Any] = None,
        *,
        page_size: int = 64,
        num_natural_clusters: int = 64,
        subspace_rank: int = 32,
        cov_rank: int = 16,
        kmeans_iters: int = 10,
        seed: int = 2024,
        backend: VocabBackend = "auto",
        weight_dtype: VocabWeightDtype = "auto",
        consume_weight: bool = False,
    ) -> "CertifiedVocabSoftmax":
        """Build a certified exact-partition index from an ``[V, D]`` output weight matrix.

        Streams ``[V, D]`` in bounded ``<= 64 MB`` chunks so even ``248K x 2,048`` ``BF16`` (``1.017 GB``)
        output heads build in ``< 2.0 GiB`` peak RSS without allocating dense ``float64`` copies.
        """
        if backend not in ("auto", "metal", "numpy"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'metal', or 'numpy'.")
        if weight_dtype not in ("auto", "bf16", "fp32", "fp64"):
            raise ValueError(f"Unsupported weight_dtype={weight_dtype!r}; expected 'auto', 'bf16', 'fp32', or 'fp64'.")

        w_src = _WeightSource(weight)
        V, D = w_src.shape
        if D < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {D}")
        b_vec: Optional[np.ndarray] = None
        if bias is not None:
            b_vec, _, _ = cls._unpack_array(bias)
            b_vec = b_vec.reshape(V)

        B_V = max(4, min(int(page_size), V))
        r_cov = max(1, min(int(cov_rank), D - 2))
        r_sub = max(r_cov + 1, min(int(subspace_rank), D - 1))

        # Resolve backend & target weight representation
        metal_lib: Optional[_MetalVocabLibrary] = None
        if backend == "metal":
            if weight_dtype == "fp64":
                raise ValueError("Apple Metal GPU backend supports 'bf16' or 'fp32' weights, not 'fp64'.")
            metal_lib = _try_get_metal_lib(raise_on_error=True)
        elif backend == "auto" and weight_dtype != "fp64" and D <= 6656 and B_V <= 128 and r_sub <= 128 and r_cov <= 64:
            metal_lib = _try_get_metal_lib(raise_on_error=False)

        use_metal = metal_lib is not None
        resolved_wdtype: Literal["bf16", "fp32", "fp64"]
        if weight_dtype != "auto":
            resolved_wdtype = weight_dtype
        elif w_src.is_input_bf16 or w_src.is_input_fp16:
            resolved_wdtype = "bf16"
        elif use_metal:
            # Large LLM output heads (>= 32M params, e.g. 128K-248K x 2048) default to BF16 (2 B/param);
            # small/medium float32/float64 matrices keep full IEEE FP32 on Metal.
            resolved_wdtype = "bf16" if (V * D >= 32_000_000) else "fp32"
        else:
            resolved_wdtype = "fp32" if w_src.is_input_fp32 else "fp64"

        sketch_bf16 = use_metal or (resolved_wdtype in ("bf16", "fp32"))

        # 1. Chunked top-r_sub principal eigenbasis P_sub (D x r_sub) — L2-resident <= 8.4 MB chunks!
        row_chunk = 512
        use_f32_gram = (V > 32768) and (resolved_wdtype in ("bf16", "fp32"))
        sum_w = np.zeros((1, D), dtype=np.float64)
        for lo in range(0, V, row_chunk):
            hi = min(V, lo + row_chunk)
            if use_f32_gram:
                sum_w += np.sum(w_src.rows_as_f32(slice(lo, hi)), axis=0, keepdims=True, dtype=np.float64)
            else:
                sum_w += np.sum(w_src.rows_as_target_f64(slice(lo, hi), resolved_wdtype), axis=0, keepdims=True)
        mean_w = sum_w / float(V)
        mean_w_f32 = mean_w.astype(np.float32)

        gram = np.zeros((D, D), dtype=np.float64)
        for lo in range(0, V, row_chunk):
            hi = min(V, lo + row_chunk)
            if use_f32_gram:
                wc32 = w_src.rows_as_f32(slice(lo, hi)) - mean_w_f32
                gram += (wc32.T @ wc32).astype(np.float64)
                del wc32
            else:
                wc = w_src.rows_as_target_f64(slice(lo, hi), resolved_wdtype) - mean_w
                gram += wc.T @ wc
                del wc
        _, eigvecs = np.linalg.eigh(gram)
        del gram, mean_w, mean_w_f32, sum_w
        P_sub = np.ascontiguousarray(eigvecs[:, ::-1][:, :r_sub], dtype=np.float64)
        del eigvecs
        orth_defect = float(np.linalg.norm(P_sub.T @ P_sub - np.eye(r_sub), ord=2))

        # 2. Chunked [Z_full | rho_full] in a single buffer (zero duplicate feat copy!)
        z_dtype = np.float32 if V > 32768 else np.float64
        P_sub_f32 = P_sub.astype(np.float32)
        feat = np.empty((V, r_sub + 1), dtype=z_dtype)
        Z_full = feat[:, :r_sub]
        wnorm_full = np.empty(V, dtype=z_dtype)
        rho_full = np.empty(V, dtype=z_dtype)
        for lo in range(0, V, row_chunk):
            hi = min(V, lo + row_chunk)
            if use_f32_gram:
                w32 = w_src.rows_as_f32(slice(lo, hi))
                z32 = w32 @ P_sub_f32
                w_sq = np.sum(w32 * w32, axis=1, dtype=np.float64)
                z_sq = np.sum(z32 * z32, axis=1, dtype=np.float64)
                Z_full[lo:hi] = z32
                wnorm_full[lo:hi] = np.sqrt(w_sq).astype(z_dtype)
                rho_v = np.sqrt(np.maximum(w_sq - z_sq, 0.0)).astype(z_dtype)
                rho_full[lo:hi] = rho_v
                feat[lo:hi, r_sub] = rho_v
                del w32, z32
            else:
                w_ch = w_src.rows_as_target_f64(slice(lo, hi), resolved_wdtype)
                z_ch = w_ch @ P_sub
                w_sq = np.sum(w_ch * w_ch, axis=1)
                z_sq = np.sum(z_ch * z_ch, axis=1)
                Z_full[lo:hi] = z_ch.astype(z_dtype, copy=False)
                wnorm_full[lo:hi] = np.sqrt(w_sq).astype(z_dtype, copy=False)
                rho_v = np.sqrt(np.maximum(w_sq - z_sq, 0.0)).astype(z_dtype, copy=False)
                rho_full[lo:hi] = rho_v
                feat[lo:hi, r_sub] = rho_v
                del w_ch, z_ch
        del P_sub_f32

        # 3. Chunked Natural k-means clustering in [Z_full, rho_full] (<= 16 MB scratch instead of 762 MB!)
        C_nat = max(1, min(int(num_natural_clusters), max(1, V // B_V)))
        rng = np.random.default_rng(seed)
        centers = feat[rng.choice(V, size=C_nat, replace=False)].copy()
        assign = np.zeros(V, dtype=np.int64)
        km_chunk = 16384
        two_z = z_dtype(2.0)
        for _ in range(max(1, int(kmeans_iters))):
            c_sq = np.sum(centers * centers, axis=1)[None, :]
            for km_lo in range(0, V, km_chunk):
                km_hi = min(V, km_lo + km_chunk)
                dots_km = feat[km_lo:km_hi] @ centers.T
                dots_km *= -two_z
                dots_km += c_sq
                assign[km_lo:km_hi] = np.argmin(dots_km, axis=1)
                del dots_km
            counts_k = np.bincount(assign, minlength=C_nat)
            nz = counts_k > 0
            inv_cnt = np.zeros(C_nat, dtype=np.float64)
            inv_cnt[nz] = 1.0 / counts_k[nz]
            for r_col in range(r_sub + 1):
                sums_col = np.bincount(assign, weights=feat[:, r_col], minlength=C_nat)
                centers[nz, r_col] = (sums_col[nz] * inv_cnt[nz]).astype(z_dtype)
        del centers

        # 4. Split each natural cluster into balanced fixed-capacity pages of <= B_V rows
        pc0_rank = np.argsort(np.argsort(Z_full[:, 0]))
        sort_order = np.argsort(assign.astype(np.float64) * 1e9 + pc0_rank.astype(np.float64))
        sorted_c = assign[sort_order]
        boundaries = [0] + [i for i in range(1, V) if sorted_c[i] != sorted_c[i - 1]] + [V]
        runs = [(boundaries[i], boundaries[i + 1] - boundaries[i]) for i in range(len(boundaries) - 1)]
        n_pages_list = [(rlen + B_V - 1) // B_V for _, rlen in runs]
        C_pages = int(sum(n_pages_list))
        del assign, pc0_rank, sorted_c

        if use_metal and C_pages > 4096:
            if backend == "metal":
                raise RuntimeError(f"num_pages={C_pages} exceeds Metal megakernel limit 4096; increase page_size.")
            use_metal = False
            metal_lib = None

        page_to_vocab = np.full((C_pages, B_V), -1, dtype=np.int64)
        p_idx = 0
        for (start, rlen), npg in zip(runs, n_pages_list):
            ids_run = sort_order[start : start + rlen]
            base_sz = rlen // npg
            extra = rlen % npg
            off = 0
            for g in range(npg):
                sz = base_sz + (1 if g < extra else 0)
                page_to_vocab[p_idx, :sz] = ids_run[off : off + sz]
                off += sz
                p_idx += 1
        del sort_order

        valid_mask = page_to_vocab >= 0
        safe_ids = np.maximum(page_to_vocab, 0)
        valid_f = valid_mask.astype(np.float64)
        page_counts = np.sum(valid_f, axis=1)

        vocab_to_page = np.empty(V, dtype=np.int64)
        vocab_to_slot = np.empty(V, dtype=np.int64)
        p_grid, s_grid = np.meshgrid(np.arange(C_pages), np.arange(B_V), indexing="ij")
        vocab_to_page[page_to_vocab[valid_mask]] = p_grid[valid_mask]
        vocab_to_slot[page_to_vocab[valid_mask]] = s_grid[valid_mask]
        del p_grid, s_grid

        p_chunk_z = 32
        if sketch_bf16:
            Z_pages_raw = np.empty((C_pages, B_V, r_sub), dtype=np.uint16)
        else:
            Z_pages_raw = np.empty((C_pages, B_V, r_sub), dtype=np.float16)
        eta_pages = np.empty((C_pages, B_V), dtype=z_dtype)
        for p_lo in range(0, C_pages, p_chunk_z):
            p_hi = min(C_pages, p_lo + p_chunk_z)
            vf_z = valid_f[p_lo:p_hi]
            z_ex = Z_full[safe_ids[p_lo:p_hi]].astype(np.float64) * vf_z[:, :, None]
            if sketch_bf16:
                z_u16_ch, z_rec_ch = f32_to_bf16_bits(z_ex.astype(np.float32))
                Z_pages_raw[p_lo:p_hi] = z_u16_ch
                eta_pages[p_lo:p_hi] = (np.linalg.norm(z_ex - z_rec_ch.astype(np.float64), axis=-1) * vf_z).astype(z_dtype)
            else:
                z_f16_ch = z_ex.astype(np.float16)
                Z_pages_raw[p_lo:p_hi] = z_f16_ch
                eta_pages[p_lo:p_hi] = (np.linalg.norm(z_ex - z_f16_ch.astype(np.float64), axis=-1) * vf_z).astype(z_dtype)
            del z_ex
        del Z_full, feat

        vf_zd = valid_mask.astype(z_dtype)
        rho_pages = rho_full[safe_ids] * vf_zd
        wnorm_pages = wnorm_full[safe_ids] * vf_zd
        page_max_wnorm = np.max(wnorm_pages, axis=1).astype(np.float64)
        del rho_full, wnorm_full, vf_zd, safe_ids
        gc.collect()

        if b_vec is not None:
            safe_ids_b = np.maximum(page_to_vocab, 0)
            bias_pages: Optional[np.ndarray] = b_vec[safe_ids_b] * valid_f
            del safe_ids_b
            page_bias_mean = np.sum(bias_pages, axis=1) / page_counts
            bias_dev = np.where(valid_mask, np.abs(bias_pages - page_bias_mean[:, None]), 0.0)
            page_bias_max_dev = np.max(bias_dev, axis=1)
        else:
            bias_pages = None
            page_bias_mean = np.zeros(C_pages, dtype=np.float64)
            page_bias_max_dev = np.zeros(C_pages, dtype=np.float64)

        if resolved_wdtype == "bf16":
            ieee_eps = float(max(2.5e-4, 1e-6 + 4.0 * orth_defect))
        elif resolved_wdtype == "fp32":
            ieee_eps = float(max(2.5e-5, 1e-6 + 4.0 * orth_defect))
        else:
            ieee_eps = float(1e-11 + 4.0 * orth_defect)

        # 5. Allocate target Unified-Memory MTLBuffer (or NumPy W_pages) FIRST and scatter sequentially in ONE pass!
        metal_handle: Optional[int] = None
        if use_metal:
            assert metal_lib is not None
            z_u16 = np.ascontiguousarray(Z_pages_raw, dtype=np.uint16)
            r4 = r_sub // 4
            z_parts: List[np.ndarray] = []
            if r4 > 0 and ((r_sub * B_V) % 4 == 0):
                z_parts.append(
                    np.transpose(z_u16[:, :, : r4 * 4].reshape(C_pages, B_V, r4, 4), (0, 2, 1, 3)).reshape(C_pages, -1)
                )
                if r4 * 4 < r_sub:
                    z_parts.append(np.transpose(z_u16[:, :, r4 * 4 :], (0, 2, 1)).reshape(C_pages, -1))
            else:
                z_parts.append(np.transpose(z_u16, (0, 2, 1)).reshape(C_pages, -1))
            z_t4_np = np.ascontiguousarray(np.concatenate(z_parts, axis=1), dtype=np.uint16)
            del z_parts, z_u16

            bias_f32 = (
                bias_pages.astype(np.float32)
                if bias_pages is not None
                else np.zeros((C_pages, B_V), dtype=np.float32)
            )
            tok_b_np = np.ascontiguousarray(
                np.stack(
                    [
                        eta_pages.astype(np.float32),
                        rho_pages.astype(np.float32),
                        wnorm_pages.astype(np.float32),
                        bias_f32,
                    ],
                    axis=-1,
                ),
                dtype=np.float32,
            )
            del bias_f32
            p2v_i32 = np.ascontiguousarray(page_to_vocab, dtype=np.int32)
            vflat_i32 = np.ascontiguousarray(vocab_to_page * B_V + vocab_to_slot, dtype=np.int32)
            psub_t_f32 = np.ascontiguousarray(P_sub.T, dtype=np.float32)

            w_dtype_code = 0 if resolved_wdtype == "bf16" else 1
            null_vp = ctypes.c_void_p(0)
            raw_handle = metal_lib.lib.epv_metal_create(
                ctypes.c_uint32(V),
                ctypes.c_uint32(D),
                ctypes.c_uint32(C_pages),
                ctypes.c_uint32(B_V),
                ctypes.c_uint32(r_sub),
                ctypes.c_uint32(r_cov),
                ctypes.c_uint32(w_dtype_code),
                ctypes.c_float(ieee_eps),
                _ptr(z_t4_np),
                _ptr(tok_b_np),
                _ptr(p2v_i32),
                _ptr(vflat_i32),
                _ptr(psub_t_f32),
                null_vp,
                null_vp,
                null_vp,
                null_vp,
            )
            del z_t4_np, tok_b_np, p2v_i32, vflat_i32, psub_t_f32

            if not raw_handle:
                if backend == "metal":
                    raise RuntimeError("epv_metal_create returned NULL while initializing Metal megakernel.")
                use_metal = False
                metal_lib = None
                if weight_dtype == "auto" and not (w_src.is_input_bf16 or w_src.is_input_fp16 or w_src.is_input_fp32):
                    resolved_wdtype = "fp64"
                    ieee_eps = float(1e-11 + 4.0 * orth_defect)
            else:
                metal_handle = int(raw_handle)
                dst_ptr = int(metal_lib.lib.epv_metal_w_pages_ptr(ctypes.c_void_p(metal_handle)))
                elem_bytes = 2 if w_dtype_code == 0 else 4
                total_elems = C_pages * B_V * D
                c_arr_type = (ctypes.c_uint16 if w_dtype_code == 0 else ctypes.c_float) * total_elems
                c_buf = c_arr_type.from_address(dst_ptr)
                W_pages_out = np.ctypeslib.as_array(c_buf).reshape(C_pages, B_V, D)
                assert W_pages_out.itemsize == elem_bytes
                W_pages_out.fill(0)

        if not use_metal:
            if resolved_wdtype == "bf16":
                W_pages_out = np.zeros((C_pages, B_V, D), dtype=np.uint16)
            elif resolved_wdtype == "fp32":
                W_pages_out = np.zeros((C_pages, B_V, D), dtype=np.float32)
            else:
                W_pages_out = np.zeros((C_pages, B_V, D), dtype=np.float64)

        for r_lo in range(0, V, row_chunk):
            r_hi = min(V, r_lo + row_chunk)
            p_dst = vocab_to_page[r_lo:r_hi]
            s_dst = vocab_to_slot[r_lo:r_hi]
            if resolved_wdtype == "bf16":
                W_pages_out[p_dst, s_dst] = w_src.rows_as_bf16_u16(slice(r_lo, r_hi))
            elif resolved_wdtype == "fp32":
                W_pages_out[p_dst, s_dst] = w_src.rows_as_f32(slice(r_lo, r_hi))
            else:
                W_pages_out[p_dst, s_dst] = w_src.rows_as_target_f64(slice(r_lo, r_hi), "fp64")

        if consume_weight:
            w_src.release_storage_if_consumed()
            gc.collect()

        # 6. Page-chunked centroids, 3-band radii, exact r_cov covariance, & Pythagorean tail spectral norm via BLAS @
        page_centroids = np.empty((C_pages, D), dtype=np.float64)
        page_cov_par = np.empty((C_pages, r_cov, r_cov), dtype=np.float64)
        page_full_radii = np.empty(C_pages, dtype=np.float64)
        page_two_radii = np.empty((C_pages, 2), dtype=np.float64)
        page_band_radii = np.empty((C_pages, 3), dtype=np.float64)
        page_band_var_mean = np.empty((C_pages, 2), dtype=np.float64)
        page_tail_sqrt_eigmax = np.empty(C_pages, dtype=np.float64)

        dim_b1 = float(max(r_sub - r_cov, 1))
        dim_b2 = float(max(D - r_sub, 1))
        p_chunk = max(4, min(8, (2 * 1024 * 1024) // max(B_V * D, 1)))

        for p_lo in range(0, C_pages, p_chunk):
            p_hi = min(C_pages, p_lo + p_chunk)
            n_p = p_hi - p_lo
            if resolved_wdtype == "bf16":
                w_ch_f64 = bf16_bits_to_f32(W_pages_out[p_lo:p_hi]).astype(np.float64)
            else:
                w_ch_f64 = W_pages_out[p_lo:p_hi].astype(np.float64, copy=False)

            vf_s = valid_f[p_lo:p_hi]
            cnt_s = page_counts[p_lo:p_hi]
            cent_s = np.sum(w_ch_f64, axis=1) / cnt_s[:, None]
            page_centroids[p_lo:p_hi] = cent_s

            dw = (w_ch_f64 - cent_s[:, None, :]) * vf_s[:, :, None]
            d_sub = (dw.reshape(n_p * B_V, D) @ P_sub).reshape(n_p, B_V, r_sub) * vf_s[:, :, None]
            d0 = d_sub[:, :, :r_cov]
            d1 = d_sub[:, :, r_cov:]

            page_cov_par[p_lo:p_hi] = (np.swapaxes(d0, 1, 2) @ d0) / cnt_s[:, None, None]
            sq_full = np.sum(dw * dw, axis=-1)
            sq0 = np.sum(d0 * d0, axis=-1)
            sq1 = np.sum(d1 * d1, axis=-1)
            sq_tail_cov = np.maximum(sq_full - sq0, 0.0)
            sq2 = np.maximum(sq_tail_cov - sq1, 0.0)

            r_full = np.max(np.sqrt(sq_full), axis=1)
            r0 = np.max(np.sqrt(sq0), axis=1)
            r_tc = np.max(np.sqrt(sq_tail_cov), axis=1)
            r1 = np.max(np.sqrt(sq1), axis=1)
            r2 = np.max(np.sqrt(sq2), axis=1)

            page_full_radii[p_lo:p_hi] = r_full
            page_two_radii[p_lo:p_hi] = np.stack([r0, r_tc], axis=1)
            page_band_radii[p_lo:p_hi] = np.stack([r0, r1, r2], axis=1)
            page_band_var_mean[p_lo:p_hi] = np.stack(
                [np.sum(sq1, axis=1) / (cnt_s * dim_b1), np.sum(sq2, axis=1) / (cnt_s * dim_b2)],
                axis=1,
            )

            gram_t = ((dw @ np.swapaxes(dw, 1, 2)) - (d0 @ np.swapaxes(d0, 1, 2))) / cnt_s[:, None, None]
            eigs_top = np.linalg.eigvalsh(gram_t)[:, -1]
            page_tail_sqrt_eigmax[p_lo:p_hi] = np.sqrt(np.maximum(eigs_top, 0.0))
            del w_ch_f64, dw, d_sub, gram_t

        if use_metal:
            assert metal_lib is not None and metal_handle is not None
            cent_f32 = np.ascontiguousarray(page_centroids, dtype=np.float32)
            pmeta_f32 = np.ascontiguousarray(
                np.stack(
                    [
                        page_counts.astype(np.float32),
                        np.log(np.maximum(page_counts, 1.0)).astype(np.float32),
                        page_bias_mean.astype(np.float32),
                        page_bias_max_dev.astype(np.float32),
                        page_full_radii.astype(np.float32),
                        page_two_radii[:, 0].astype(np.float32),
                        page_two_radii[:, 1].astype(np.float32),
                        page_band_radii[:, 0].astype(np.float32),
                        page_band_radii[:, 1].astype(np.float32),
                        page_band_radii[:, 2].astype(np.float32),
                        page_max_wnorm.astype(np.float32),
                        page_tail_sqrt_eigmax.astype(np.float32),
                    ],
                    axis=-1,
                ),
                dtype=np.float32,
            )
            bvmean_f32 = np.ascontiguousarray(page_band_var_mean, dtype=np.float32)
            tri_i, tri_j = np.triu_indices(r_cov)
            cov_pk_f32 = np.ascontiguousarray(page_cov_par[:, tri_i, tri_j], dtype=np.float32)
            metal_lib.lib.epv_metal_set_page_envelopes(
                ctypes.c_void_p(metal_handle),
                _ptr(cent_f32),
                _ptr(pmeta_f32),
                _ptr(bvmean_f32),
                _ptr(cov_pk_f32),
            )
            del cent_f32, pmeta_f32, bvmean_f32, cov_pk_f32

        return cls(
            vocab_size=V,
            hidden_dim=D,
            page_size=B_V,
            num_pages=C_pages,
            subspace_rank=r_sub,
            cov_rank=r_cov,
            P_sub=P_sub,
            W_pages=W_pages_out,
            bias_pages=bias_pages,
            Z_pages_raw=Z_pages_raw,
            sketch_is_bf16=sketch_bf16,
            weight_dtype_name=resolved_wdtype,
            eta_pages=eta_pages,
            rho_pages=rho_pages,
            wnorm_pages=wnorm_pages,
            page_to_vocab=page_to_vocab,
            vocab_to_page=vocab_to_page,
            vocab_to_slot=vocab_to_slot,
            page_counts=page_counts,
            page_centroids=page_centroids,
            page_bias_mean=page_bias_mean,
            page_bias_max_dev=page_bias_max_dev,
            page_full_radii=page_full_radii,
            page_two_radii=page_two_radii,
            page_band_radii=page_band_radii,
            page_max_wnorm=page_max_wnorm,
            page_cov_par=page_cov_par,
            page_band_var_mean=page_band_var_mean,
            page_tail_sqrt_eigmax=page_tail_sqrt_eigmax,
            ieee_eps=ieee_eps,
            metal_lib=metal_lib,
            metal_handle=metal_handle,
        )

    def _get_z_pages_f64(self) -> np.ndarray:
        if self.Z_pages_f64 is None:
            if self._sketch_is_bf16:
                self.Z_pages_f64 = bf16_bits_to_f32(self.Z_pages_f16).astype(np.float64)
            else:
                self.Z_pages_f64 = self.Z_pages_f16.astype(np.float64)
        return self.Z_pages_f64

    def _eval_flat_rows_np(self, flat_indices: np.ndarray, h_vec: np.ndarray, inv_T: float = 1.0) -> np.ndarray:
        """Evaluate dot products on flat ``C * B_V`` slots in ``W_pages`` for one already-``inv_T``-scaled query."""
        D = self.hidden_dim
        w_flat = self.W_pages.reshape(self.num_pages * self.page_size, D)[flat_indices]
        if self.weight_dtype_name == "bf16":
            w_f32 = bf16_bits_to_f32(w_flat)
            dots = _dot_rows_simd32_f32(w_f32, h_vec.astype(np.float32)).astype(np.float64)
            if self.bias_pages is not None:
                b_f32 = self.bias_pages.reshape(-1)[flat_indices].astype(np.float32) * np.float32(inv_T)
                dots = (dots.astype(np.float32) + b_f32).astype(np.float64)
            return dots
        if self.weight_dtype_name == "fp32":
            dots = _dot_rows_simd32_f32(w_flat, h_vec.astype(np.float32)).astype(np.float64)
            if self.bias_pages is not None:
                b_f32 = self.bias_pages.reshape(-1)[flat_indices].astype(np.float32) * np.float32(inv_T)
                dots = (dots.astype(np.float32) + b_f32).astype(np.float64)
            return dots
        dots = w_flat @ h_vec
        if self.bias_pages is not None:
            dots = dots + inv_T * self.bias_pages.reshape(-1)[flat_indices]
        return dots

    def _project_query_bands(self, h_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_sq = np.sum(h_f * h_f, axis=-1, keepdims=True)
        h_norm = np.sqrt(h_sq)
        h_sub = h_f @ self.P_sub
        b0_sq = np.sum(h_sub[:, : self.cov_rank] ** 2, axis=-1)
        b1_sq = np.sum(h_sub[:, self.cov_rank :] ** 2, axis=-1)
        b2_sq = np.maximum(h_sq[:, 0] - (b0_sq + b1_sq), 0.0)
        bnorms = np.stack([np.sqrt(b0_sq), np.sqrt(b1_sq), np.sqrt(b2_sq)], axis=-1)
        return h_sub, h_norm, bnorms

    def _compute_tight_page_radius(
        self, h_norm: np.ndarray, h_band_norms: np.ndarray, slack_num: np.ndarray
    ) -> np.ndarray:
        rad_1 = h_norm * self.page_full_radii[None, :]
        h_cov_n = h_band_norms[:, 0:1]
        h_tail_n = np.linalg.norm(h_band_norms[:, 1:], axis=-1, keepdims=True)
        rad_2 = np.concatenate([h_cov_n, h_tail_n], axis=-1) @ self.page_two_radii.T
        rad_b = h_band_norms @ self.page_band_radii.T
        return np.minimum(np.minimum(rad_1, rad_2), rad_b) + slack_num

    def _compute_page_moments(
        self,
        h_f: np.ndarray,
        h_sub: np.ndarray,
        h_norm: np.ndarray,
        h_band_norms: np.ndarray,
        inv_T: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mean_logit = (h_f @ self.page_centroids.T) + inv_T * self.page_bias_mean[None, :]
        slack_num = self.ieee_eps * h_norm * self.page_max_wnorm[None, :] + abs(inv_T) * self.page_bias_max_dev[None, :]
        band_rad = self._compute_tight_page_radius(h_norm, h_band_norms, slack_num)

        h0 = h_sub[:, : self.cov_rank]
        h0_outer = (h0[:, :, None] * h0[:, None, :]).reshape(h_f.shape[0], self.cov_rank * self.cov_rank)
        cov_flat = self.page_cov_par.reshape(self.num_pages, self.cov_rank * self.cov_rank)
        var_par = np.maximum(h0_outer @ cov_flat.T, 0.0)

        tail_bnorms = h_band_norms[:, 1:]
        var_tail_est = (tail_bnorms * tail_bnorms) @ self.page_band_var_mean.T
        var_m_est = var_par + var_tail_est

        h_tail_norm = np.linalg.norm(tail_bnorms, axis=-1, keepdims=True)
        sigma_ub = np.sqrt(var_par) + (h_tail_norm * self.page_tail_sqrt_eigmax[None, :]) + slack_num
        var_ub = sigma_ub * sigma_ub
        return mean_logit, band_rad, var_m_est, var_ub

    def _eval_pages_exact(self, h_f: np.ndarray, page_idx: np.ndarray, inv_T: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        N, K = page_idx.shape
        B_V = self.page_size
        v_ids = self.page_to_vocab[page_idx].reshape(N, K * B_V)
        if self.weight_dtype_name in ("bf16", "fp32"):
            logits = np.empty((N, K * B_V), dtype=np.float64)
            slot_offs = np.arange(B_V, dtype=np.int64)[None, :]
            for i in range(N):
                flat_slots = (page_idx[i, :, None] * B_V + slot_offs).reshape(-1)
                logits[i] = self._eval_flat_rows_np(flat_slots, h_f[i], inv_T=inv_T)
        else:
            W_sel = self.W_pages[page_idx].reshape(N, K * B_V, self.hidden_dim)
            logits = np.einsum("nkd,nd->nk", W_sel, h_f)
            if self.bias_pages is not None:
                logits = logits + inv_T * self.bias_pages[page_idx].reshape(N, K * B_V)
        logits = np.where(v_ids >= 0, logits, -np.inf)
        return logits, v_ids

    def dense_gemv(self, h: Any, *, temperature: float = 1.0) -> Tuple[Any, Any, Any]:
        """Reference dense ``[V, D]`` GEMV returning ``(top1_ids, top1_logits, log_z)``."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if self.uses_metal:
            assert self._metal_lib is not None and self._metal_handle is not None
            h_f32, is_torch, dev = self._unpack_query_f32(h)
            h_2d = h_f32[None, :] if h_f32.ndim == 1 else h_f32
            N, D = h_2d.shape
            if D != self.hidden_dim:
                raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")
            ids = np.empty((N,), dtype=np.int32)
            lgs = np.empty((N,), dtype=np.float32)
            lse = np.empty((N,), dtype=np.float32)
            rc = self._metal_lib.lib.epv_metal_dense_gemv(
                ctypes.c_void_p(self._metal_handle),
                _ptr(h_2d),
                ctypes.c_uint32(N),
                ctypes.c_float(float(temperature)),
                _ptr(ids),
                _ptr(lgs),
                _ptr(lse),
            )
            if rc != 0:
                raise RuntimeError(f"epv_metal_dense_gemv failed with rc={rc}")
            return (
                self._pack_array(ids.astype(np.int64), is_torch, dev, "int"),
                self._pack_array(lgs.astype(np.float64), is_torch, dev, "float"),
                self._pack_array(lse.astype(np.float64), is_torch, dev, "float"),
            )

        h_raw, is_torch, dev = self._unpack_array(h)
        h_2d = h_raw[None, :] if h_raw.ndim == 1 else h_raw
        N, D = h_2d.shape
        if D != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")
        inv_T = 1.0 / float(temperature)
        h_f = (
            (h_2d.astype(np.float32) * np.float32(inv_T)).astype(np.float64)
            if self.weight_dtype_name in ("bf16", "fp32")
            else (h_2d * inv_T)
        )
        all_pages = np.broadcast_to(np.arange(self.num_pages, dtype=np.int64)[None, :], (N, self.num_pages))
        lgs_all, vids_all = self._eval_pages_exact(h_f, all_pages, inv_T=inv_T)
        best_lgs = np.max(lgs_all, axis=-1)
        best_ids = np.array(
            [int(np.min(vids_all[i][lgs_all[i] == best_lgs[i]])) for i in range(N)],
            dtype=np.int64,
        )
        lse = np.asarray(_logsumexp_np(lgs_all, axis=-1), dtype=np.float64).reshape(N)
        return (
            self._pack_array(best_ids, is_torch, dev, "int"),
            self._pack_array(best_lgs, is_torch, dev, "float"),
            self._pack_array(lse, is_torch, dev, "float"),
        )

    def certified_top1(
        self,
        h: Any,
        *,
        init_tokens: int = 32,
        fast_cap_tokens: int = 256,
    ) -> CertifiedTop1Result:
        """Return exact ``Top-1`` token IDs & logits (``0.0%`` argmax error) via Cauchy-Schwarz pruning."""
        if self.uses_metal:
            assert self._metal_lib is not None and self._metal_handle is not None
            h_f32, is_torch, dev = self._unpack_query_f32(h)
            h_2d = h_f32[None, :] if h_f32.ndim == 1 else h_f32
            N, D = h_2d.shape
            if D != self.hidden_dim:
                raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")
            ids = np.empty((N,), dtype=np.int32)
            lgs = np.empty((N,), dtype=np.float32)
            rows = np.empty((N,), dtype=np.float32)
            rc = self._metal_lib.lib.epv_metal_certified_top1(
                ctypes.c_void_p(self._metal_handle),
                _ptr(h_2d),
                ctypes.c_uint32(N),
                _ptr(ids),
                _ptr(lgs),
                _ptr(rows),
            )
            if rc != 0:
                raise RuntimeError(f"epv_metal_certified_top1 failed with rc={rc}")
            k0 = min(max(4, int(init_tokens)), self.vocab_size)
            k_fast = min(max(k0, int(fast_cap_tokens)), self.vocab_size)
            rows_f64 = rows.astype(np.float64)
            return CertifiedTop1Result(
                top1_ids=self._pack_array(ids.astype(np.int64), is_torch, dev, "int"),
                top1_logits=self._pack_array(lgs.astype(np.float64), is_torch, dev, "float"),
                per_token_rows_read=self._pack_array(rows_f64, is_torch, dev, "float"),
                mean_row_fraction=float(np.mean(rows_f64)) / float(self.vocab_size),
                fastpath_certified_rate=float(np.mean(rows_f64 <= float(k_fast))),
            )

        h_raw, is_torch, dev = self._unpack_array(h)
        h_2d = h_raw[None, :] if h_raw.ndim == 1 else h_raw
        h_f = h_2d.astype(np.float32).astype(np.float64) if self.weight_dtype_name in ("bf16", "fp32") else h_2d
        N, D = h_f.shape
        if D != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")

        C, B_V = self.num_pages, self.page_size
        V_pad = C * B_V
        Z_flat = self._get_z_pages_f64().reshape(V_pad, self.subspace_rank)
        eta_flat = self.eta_pages.reshape(V_pad)
        rho_flat = self.rho_pages.reshape(V_pad)
        wnorm_flat = self.wnorm_pages.reshape(V_pad)
        vid_flat = self.page_to_vocab.reshape(V_pad)
        valid_flat = vid_flat >= 0
        bias_flat = self.bias_pages.reshape(V_pad) if self.bias_pages is not None else None

        h_sub, h_norm, h_band_norms = self._project_query_bands(h_f)
        h_par_norm = np.linalg.norm(h_sub, axis=-1, keepdims=True)
        h_perp_norm = h_band_norms[:, 2:3]

        dot_par = h_sub @ Z_flat.T
        if bias_flat is not None:
            dot_par = dot_par + bias_flat[None, :]
        dot_par = np.where(valid_flat[None, :], dot_par, -np.inf)

        tok_ub = dot_par + (
            h_par_norm * eta_flat[None, :]
            + h_perp_norm * rho_flat[None, :]
            + self.ieee_eps * h_norm * wnorm_flat[None, :]
        )

        k0 = min(max(4, int(init_tokens)), self.vocab_size)
        k_fast = min(max(k0, int(fast_cap_tokens)), self.vocab_size)
        tie_eps = 1e-4 if self.weight_dtype_name in ("bf16", "fp32") else 0.0

        best_ids = np.empty(N, dtype=np.int64)
        best_logits = np.empty(N, dtype=np.float64)
        rows_read = np.empty(N, dtype=np.float64)
        fast_certs = 0

        for i in range(N):
            s_i = dot_par[i]
            top0 = np.argpartition(s_i, -k0)[-k0:]
            lg0 = self._eval_flat_rows_np(top0, h_f[i], inv_T=1.0)
            l_max = float(np.max(lg0))
            vids0 = vid_flat[top0]
            best_v = int(np.min(vids0[lg0 == l_max]))
            evaluated_mask = np.zeros(V_pad, dtype=bool)
            evaluated_mask[top0] = True

            survivors = np.flatnonzero(valid_flat & (~evaluated_mask) & (tok_ub[i] >= (l_max - tie_eps) if tie_eps > 0.0 else (tok_ub[i] > l_max)))
            if survivors.size <= (k_fast - k0):
                fast_certs += 1
            if survivors.size > 0:
                lg_s = self._eval_flat_rows_np(survivors, h_f[i], inv_T=1.0)
                s_max = float(np.max(lg_s))
                vids_s = vid_flat[survivors]
                if s_max > l_max:
                    l_max = s_max
                    best_v = int(np.min(vids_s[lg_s == s_max]))
                elif s_max == l_max:
                    best_v = min(best_v, int(np.min(vids_s[lg_s == s_max])))

            best_ids[i] = best_v
            best_logits[i] = l_max
            rows_read[i] = float(k0 + survivors.size)

        return CertifiedTop1Result(
            top1_ids=self._pack_array(best_ids, is_torch, dev, "int"),
            top1_logits=self._pack_array(best_logits, is_torch, dev, "float"),
            per_token_rows_read=self._pack_array(rows_read, is_torch, dev, "float"),
            mean_row_fraction=float(np.mean(rows_read)) / float(self.vocab_size),
            fastpath_certified_rate=float(fast_certs) / float(N),
        )

    def estimate_partition(
        self,
        h: Any,
        *,
        top_k_pages: int = 4,
        mode: VocabPartitionMode = "m_projection",
        temperature: float = 1.0,
        anytime_rel_tol: float = 0.05,
        anytime_max_pages: Optional[int] = None,
        anytime_step_pages: int = 4,
    ) -> PartitionEstimateResult:
        """Estimate ``log Z(h / T)`` with certified two-sided ``log_z_i_lb <= log Z <= log_z_ub`` bounds."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if mode not in _MODE_TO_ID:
            raise ValueError(f"Unknown mode={mode!r}")

        C = self.num_pages
        K_init = max(1, min(int(top_k_pages), C))
        max_p = C if anytime_max_pages is None else min(C, max(K_init, int(anytime_max_pages)))

        if self.uses_metal:
            assert self._metal_lib is not None and self._metal_handle is not None
            h_f32, is_torch, dev = self._unpack_query_f32(h)
            h_2d = h_f32[None, :] if h_f32.ndim == 1 else h_f32
            N, D = h_2d.shape
            if D != self.hidden_dim:
                raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")
            z_est = np.empty((N,), dtype=np.float32)
            z_i = np.empty((N,), dtype=np.float32)
            z_m = np.empty((N,), dtype=np.float32)
            z_ub = np.empty((N,), dtype=np.float32)
            rows = np.empty((N,), dtype=np.float32)
            rel_g = np.empty((N,), dtype=np.float32)
            rc = self._metal_lib.lib.epv_metal_estimate_partition(
                ctypes.c_void_p(self._metal_handle),
                _ptr(h_2d),
                ctypes.c_uint32(N),
                ctypes.c_uint32(_MODE_TO_ID[mode]),
                ctypes.c_uint32(K_init),
                ctypes.c_float(float(temperature)),
                ctypes.c_float(float(anytime_rel_tol)),
                ctypes.c_uint32(max_p),
                ctypes.c_uint32(max(1, int(anytime_step_pages))),
                _ptr(z_est),
                _ptr(z_i),
                _ptr(z_m),
                _ptr(z_ub),
                _ptr(rows),
                _ptr(rel_g),
            )
            if rc != 0:
                raise RuntimeError(f"epv_metal_estimate_partition failed with rc={rc}")
            rows_f64 = rows.astype(np.float64)
            return PartitionEstimateResult(
                log_z_est=self._pack_array(z_est.astype(np.float64), is_torch, dev),
                log_z_i_lb=self._pack_array(z_i.astype(np.float64), is_torch, dev),
                log_z_ub=self._pack_array(z_ub.astype(np.float64), is_torch, dev),
                log_z_m=self._pack_array(z_m.astype(np.float64), is_torch, dev),
                per_token_rows_read=self._pack_array(rows_f64, is_torch, dev),
                mean_row_fraction=float(np.mean(rows_f64)) / float(self.vocab_size),
                rel_sandwich_gap=self._pack_array(rel_g.astype(np.float64), is_torch, dev),
            )

        h_raw, is_torch, dev = self._unpack_array(h)
        h_2d = h_raw[None, :] if h_raw.ndim == 1 else h_raw
        N, D = h_2d.shape
        if D != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")

        inv_T = 1.0 / float(temperature)
        h_f = (
            (h_2d.astype(np.float32) * np.float32(inv_T)).astype(np.float64)
            if self.weight_dtype_name in ("bf16", "fp32")
            else (h_2d * inv_T)
        )
        h_sub, h_norm, h_band_norms = self._project_query_bands(h_f)
        mean_lg, band_rad, var_m, var_ub = self._compute_page_moments(h_f, h_sub, h_norm, h_band_norms, inv_T=inv_T)

        delta_ub = bennett_bounded_variance_cgf(var_ub, band_rad)
        delta_m = right_truncated_normal_cgf(var_m, band_rad, bennett_cap=delta_ub)

        sk_dots = (h_sub @ self._get_z_pages_f64().reshape(C * self.page_size, self.subspace_rank).T).reshape(
            N, C, self.page_size
        )
        if self.bias_pages is not None:
            sk_dots = sk_dots + inv_T * self.bias_pages[None, :, :]
        sk_dots = np.where(self.valid_slot_mask[None, :, :], sk_dots, -np.inf)
        page_sketch_peak = np.max(sk_dots, axis=-1)

        page_mass_score = np.maximum(self.page_log_counts[None, :] + mean_lg + delta_m, page_sketch_peak)
        lb_jitter = self.ieee_eps * h_norm * self.page_max_wnorm[None, :]

        lse_i = np.empty(N, dtype=np.float64)
        lse_m = np.empty(N, dtype=np.float64)
        lse_ub = np.empty(N, dtype=np.float64)
        lse_drop = np.empty(N, dtype=np.float64)
        rows_read = np.empty(N, dtype=np.float64)

        for i in range(N):
            order = np.argsort(-page_mass_score[i])
            act = np.zeros(C, dtype=bool)
            act[order[:K_init]] = True

            def _eval_i(mask_b: np.ndarray) -> Tuple[float, float, float, float]:
                act_ids = np.flatnonzero(mask_b)
                lgs, _ = self._eval_pages_exact(h_f[i : i + 1], act_ids[None, :], inv_T=inv_T)
                lu = float(_logsumexp_np(lgs[0]))
                cold = ~mask_b
                if not np.any(cold):
                    return lu, lu, lu, lu
                ci = float(_logsumexp_np(self.page_log_counts[cold] + mean_lg[i, cold] - lb_jitter[i, cold]))
                cm = float(_logsumexp_np(self.page_log_counts[cold] + mean_lg[i, cold] + delta_m[i, cold]))
                cub = float(_logsumexp_np(self.page_log_counts[cold] + mean_lg[i, cold] + delta_ub[i, cold]))
                return lu, float(np.logaddexp(lu, ci)), float(np.logaddexp(lu, cm)), float(np.logaddexp(lu, cub))

            lu, zi, zm, zub = _eval_i(act)
            if mode == "anytime_im_sandwich":
                while (math.exp(min(zub - zm, 30.0)) - math.exp(zi - zm)) > float(anytime_rel_tol) and int(
                    np.sum(act)
                ) < max_p:
                    cold_ids = np.flatnonzero(~act)
                    if cold_ids.size == 0:
                        break
                    gaps = (
                        self.page_log_counts[cold_ids]
                        + mean_lg[i, cold_ids]
                        + delta_ub[i, cold_ids]
                        + np.log(
                            np.maximum(
                                1.0 - np.exp(-np.maximum(delta_ub[i, cold_ids] + lb_jitter[i, cold_ids], 1e-15)),
                                1e-300,
                            )
                        )
                    )
                    k_add = min(max(1, int(anytime_step_pages)), cold_ids.size, max_p - int(np.sum(act)))
                    pick = cold_ids[np.argsort(-gaps)[:k_add]]
                    act[pick] = True
                    lu, zi, zm, zub = _eval_i(act)

            lse_drop[i], lse_i[i], lse_m[i], lse_ub[i] = lu, zi, zm, zub
            rows_read[i] = float(np.sum(self.page_counts[act]))

        rel_gap = np.maximum(np.exp(np.minimum(lse_ub - lse_m, 30.0)) - np.exp(lse_i - lse_m), 0.0)
        prim = lse_drop if mode == "sparse_drop" else (lse_i if mode == "i_projection" else lse_m)
        return PartitionEstimateResult(
            log_z_est=self._pack_array(prim, is_torch, dev),
            log_z_i_lb=self._pack_array(lse_i, is_torch, dev),
            log_z_ub=self._pack_array(lse_ub, is_torch, dev),
            log_z_m=self._pack_array(lse_m, is_torch, dev),
            per_token_rows_read=self._pack_array(rows_read, is_torch, dev),
            mean_row_fraction=float(np.mean(rows_read)) / float(self.vocab_size),
            rel_sandwich_gap=self._pack_array(rel_gap, is_torch, dev),
        )

    def verify_speculative_draft(
        self,
        h: Any,
        draft_ids: Any,
        draft_probs_q: Any,
        u_draws: Any,
        *,
        init_pages: int = 4,
        mode: VocabPartitionMode = "anytime_im_sandwich",
        temperature: float = 1.0,
        step_pages: int = 4,
    ) -> SpeculativeVerifyResult:
        """Verify speculative draft tokens ``u <= min(1, p(x)/q(x))`` with Inverse-Chan cold-page excision."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if mode not in _MODE_TO_ID:
            raise ValueError(f"Unknown mode={mode!r}")

        C = self.num_pages
        K0 = max(1, min(int(init_pages), C))

        if self.uses_metal:
            assert self._metal_lib is not None and self._metal_handle is not None
            h_f32, is_torch, dev = self._unpack_query_f32(h)
            h_2d = h_f32[None, :] if h_f32.ndim == 1 else h_f32
            N, D = h_2d.shape
            if D != self.hidden_dim:
                raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")
            d_i32 = np.ascontiguousarray(self._unpack_array(draft_ids)[0].reshape(N), dtype=np.int32)
            q_f32 = np.ascontiguousarray(np.clip(self._unpack_array(draft_probs_q)[0].reshape(N), 1e-12, 1.0), dtype=np.float32)
            u_f32 = np.ascontiguousarray(self._unpack_array(u_draws)[0].reshape(N), dtype=np.float32)

            acc_i = np.empty((N,), dtype=np.int32)
            init_res = np.empty((N,), dtype=np.int32)
            a_est = np.empty((N,), dtype=np.float32)
            a_lb = np.empty((N,), dtype=np.float32)
            a_ub = np.empty((N,), dtype=np.float32)
            d_lgs = np.empty((N,), dtype=np.float32)
            rows = np.empty((N,), dtype=np.float32)

            rc = self._metal_lib.lib.epv_metal_verify_speculative(
                ctypes.c_void_p(self._metal_handle),
                _ptr(h_2d),
                _ptr(d_i32),
                _ptr(q_f32),
                _ptr(u_f32),
                ctypes.c_uint32(N),
                ctypes.c_uint32(_MODE_TO_ID[mode]),
                ctypes.c_uint32(K0),
                ctypes.c_float(float(temperature)),
                ctypes.c_uint32(max(1, int(step_pages))),
                _ptr(acc_i),
                _ptr(init_res),
                _ptr(a_est),
                _ptr(a_lb),
                _ptr(a_ub),
                _ptr(d_lgs),
                _ptr(rows),
            )
            if rc != 0:
                raise RuntimeError(f"epv_metal_verify_speculative failed with rc={rc}")
            rows_f64 = rows.astype(np.float64)
            return SpeculativeVerifyResult(
                accepted=self._pack_array(acc_i.astype(bool), is_torch, dev, "bool"),
                accept_prob_est=self._pack_array(a_est.astype(np.float64), is_torch, dev),
                accept_prob_lb=self._pack_array(a_lb.astype(np.float64), is_torch, dev),
                accept_prob_ub=self._pack_array(a_ub.astype(np.float64), is_torch, dev),
                draft_logits=self._pack_array(d_lgs.astype(np.float64), is_torch, dev),
                per_token_rows_read=self._pack_array(rows_f64, is_torch, dev),
                mean_row_fraction=float(np.mean(rows_f64)) / float(self.vocab_size),
                decided_without_drilldown_rate=float(np.mean(init_res.astype(np.float64))),
            )

        h_raw, is_torch, dev = self._unpack_array(h)
        h_2d = h_raw[None, :] if h_raw.ndim == 1 else h_raw
        N, D = h_2d.shape
        if D != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")
        d_ids = np.asarray(self._unpack_array(draft_ids)[0], dtype=np.int64).reshape(N)
        q_probs = np.clip(self._unpack_array(draft_probs_q)[0].reshape(N), 1e-12, 1.0)
        u_vals = self._unpack_array(u_draws)[0].reshape(N)

        inv_T = 1.0 / float(temperature)
        h_f = (
            (h_2d.astype(np.float32) * np.float32(inv_T)).astype(np.float64)
            if self.weight_dtype_name in ("bf16", "fp32")
            else (h_2d * inv_T)
        )
        h_sub, h_norm, h_band_norms = self._project_query_bands(h_f)
        mean_lg, band_rad, var_m, var_ub = self._compute_page_moments(h_f, h_sub, h_norm, h_band_norms, inv_T=inv_T)
        delta_ub = bennett_bounded_variance_cgf(var_ub, band_rad)
        delta_m = right_truncated_normal_cgf(var_m, band_rad, bennett_cap=delta_ub)
        lb_jitter = self.ieee_eps * h_norm * self.page_max_wnorm[None, :]

        sk_dots = (h_sub @ self._get_z_pages_f64().reshape(C * self.page_size, self.subspace_rank).T).reshape(
            N, C, self.page_size
        )
        if self.bias_pages is not None:
            sk_dots = sk_dots + inv_T * self.bias_pages[None, :, :]
        sk_dots = np.where(self.valid_slot_mask[None, :, :], sk_dots, -np.inf)
        score_b = np.maximum(self.page_log_counts[None, :] + mean_lg + delta_m, np.max(sk_dots, axis=-1))

        d_pages = self.vocab_to_page[d_ids]
        d_slots = self.vocab_to_slot[d_ids]
        flat_draft = d_pages * self.page_size + d_slots
        if self.weight_dtype_name in ("bf16", "fp32"):
            l_draft = np.array(
                [float(self._eval_flat_rows_np(flat_draft[i : i + 1], h_f[i], inv_T=inv_T)[0]) for i in range(N)],
                dtype=np.float64,
            )
        else:
            w_draft = self.W_pages[d_pages, d_slots]
            l_draft = np.sum(h_f * w_draft, axis=-1)
            if self.bias_pages is not None:
                l_draft = l_draft + inv_T * self.bias_pages[d_pages, d_slots]

        accepted = np.empty(N, dtype=bool)
        acc_est = np.empty(N, dtype=np.float64)
        acc_lb = np.empty(N, dtype=np.float64)
        acc_ub = np.empty(N, dtype=np.float64)
        rows_read = np.empty(N, dtype=np.float64)
        decided_init_cnt = 0

        for i in range(N):
            dp = int(d_pages[i])
            m_dp = float(self.page_counts[dp])
            mu_dp = float(mean_lg[i, dp])
            ld = float(l_draft[i])
            jit_dp = float(lb_jitter[i, dp])

            has_rem = m_dp > 1.5
            m_rem = max(m_dp - 1.0, 1.0)
            diff_l = ld - mu_dp
            diff_lb = max(abs(diff_l) - jit_dp, 0.0)
            mu_ex = mu_dp - diff_l / m_rem
            vm_ex = max((m_dp * float(var_m[i, dp]) - (m_dp / m_rem) * (diff_l * diff_l)) / m_rem, 0.0)
            vub_ex = max((m_dp * float(var_ub[i, dp]) - (m_dp / m_rem) * (diff_lb * diff_lb)) / m_rem, 0.0)
            rad_ex = float(band_rad[i, dp]) + abs(diff_l) / m_rem + jit_dp
            dub_ex = float(bennett_bounded_variance_cgf(np.array([vub_ex]), np.array([rad_ex]))[0])
            dm_ex = float(
                right_truncated_normal_cgf(np.array([vm_ex]), np.array([rad_ex]), bennett_cap=np.array([dub_ex]))[0]
            )

            act = np.zeros(C, dtype=bool)
            act[np.argsort(-score_b[i])[:K0]] = True

            def _bounds_i(mask_b: np.ndarray) -> Tuple[float, float, float, float]:
                act_ids = np.flatnonzero(mask_b)
                lgs, _ = self._eval_pages_exact(h_f[i : i + 1], act_ids[None, :], inv_T=inv_T)
                lu_p = float(_logsumexp_np(lgs[0]))
                lu_ex = lu_p if mask_b[dp] else float(np.logaddexp(lu_p, ld))
                cold = ~mask_b
                if not np.any(cold):
                    return lu_ex, lu_ex, lu_ex, lu_ex
                li = self.page_log_counts + mean_lg[i] - lb_jitter[i]
                lm = self.page_log_counts + mean_lg[i] + delta_m[i]
                lub = self.page_log_counts + mean_lg[i] + delta_ub[i]
                li = np.where(cold, li, -np.inf)
                lm = np.where(cold, lm, -np.inf)
                lub = np.where(cold, lub, -np.inf)
                if not mask_b[dp]:
                    if has_rem:
                        lm_r = math.log(m_rem)
                        li[dp] = lm_r + mu_ex - 2.0 * jit_dp
                        lm[dp] = lm_r + mu_ex + dm_ex
                        lub[dp] = lm_r + mu_ex + dub_ex
                    else:
                        li[dp] = lm[dp] = lub[dp] = -np.inf
                if not np.any(np.isfinite(li)):
                    return lu_ex, lu_ex, lu_ex, lu_ex
                return (
                    lu_ex,
                    float(np.logaddexp(lu_ex, _logsumexp_np(li))),
                    float(np.logaddexp(lu_ex, _logsumexp_np(lm))),
                    float(np.logaddexp(lu_ex, _logsumexp_np(lub))),
                )

            lu, zi, zm, zub = _bounds_i(act)
            alb = min(1.0, max(0.0, math.exp(ld - zub) / float(q_probs[i])))
            aub = min(1.0, max(0.0, math.exp(ld - zi) / float(q_probs[i])))
            if u_vals[i] <= alb or u_vals[i] > aub:
                decided_init_cnt += 1
            elif mode == "anytime_im_sandwich":
                while not (u_vals[i] <= alb or u_vals[i] > aub) and int(np.sum(act)) < C:
                    cold_ids = np.flatnonzero(~act)
                    if cold_ids.size == 0:
                        break
                    gaps = self.page_log_counts[cold_ids] + mean_lg[i, cold_ids] + delta_ub[i, cold_ids]
                    k_add = min(max(1, int(step_pages)), cold_ids.size)
                    act[cold_ids[np.argsort(-gaps)[:k_add]]] = True
                    lu, zi, zm, zub = _bounds_i(act)
                    alb = min(1.0, max(0.0, math.exp(ld - zub) / float(q_probs[i])))
                    aub = min(1.0, max(0.0, math.exp(ld - zi) / float(q_probs[i])))

            z_use = lu if mode == "sparse_drop" else (zi if mode == "i_projection" else zm)
            a_est_i = min(1.0, max(0.0, math.exp(ld - z_use) / float(q_probs[i])))
            if mode == "anytime_im_sandwich":
                acc_flag = bool(u_vals[i] <= alb)
            else:
                acc_flag = bool(u_vals[i] <= a_est_i)

            accepted[i] = acc_flag
            acc_est[i] = a_est_i
            acc_lb[i] = alb
            acc_ub[i] = aub
            extra_draft_row = 0.0 if act[dp] else 1.0
            rows_read[i] = float(np.sum(self.page_counts[act])) + extra_draft_row

        return SpeculativeVerifyResult(
            accepted=self._pack_array(accepted, is_torch, dev, "bool"),
            accept_prob_est=self._pack_array(acc_est, is_torch, dev),
            accept_prob_lb=self._pack_array(acc_lb, is_torch, dev),
            accept_prob_ub=self._pack_array(acc_ub, is_torch, dev),
            draft_logits=self._pack_array(l_draft, is_torch, dev),
            per_token_rows_read=self._pack_array(rows_read, is_torch, dev),
            mean_row_fraction=float(np.mean(rows_read)) / float(self.vocab_size),
            decided_without_drilldown_rate=float(decided_init_cnt) / float(N),
        )
