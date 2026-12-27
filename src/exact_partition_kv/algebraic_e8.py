"""Algebraic 15x E8-Lattice + RoPE-Commuting Complex-Linear Block-Hadamard KV Cache
with Optional Auto-Compiled C99 ARM64 NEON / Accelerate 240-Root Zero-Dequant LUT Backend.

MIT License — Copyright (c) 2026 Jouni Helminen.
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Literal, Optional, Sequence, Tuple

import numpy as np

from .dyadic_kv import apply_rope, make_rope_thetas

E8Mode = Literal["1shell", "2shell", "two_axis"]

_CSRC_PATH = Path(__file__).resolve().parent / "_csrc" / "e8_lut_kv_neon.c"
_COMPILED_LIB_PATH: Optional[Path] = None
_ACTIVE_C_BACKEND: Optional["_C99E8Library"] = None

# Pair lookup table PAIR_IDX[a][b] in 0..27 matching _csrc/e8_lut_kv_neon.c bit-for-bit
_PAIR_IDX = np.full((8, 8), -1, dtype=np.int32)
_p_cursor = 0
for _a in range(8):
    for _b in range(_a + 1, 8):
        _PAIR_IDX[_a, _b] = _p_cursor
        _p_cursor += 1


def f32_to_fp16_bits(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert float array to physical IEEE-754 ``uint16`` FP16 bits and reconstructed ``float32``."""
    f16 = np.ascontiguousarray(np.asarray(arr, dtype=np.float32).astype(np.float16))
    u16 = np.ascontiguousarray(f16.view(np.uint16))
    return u16, f16.astype(np.float32)


def fp16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    """Reconstruct ``float32`` array from physical ``uint16`` IEEE-754 FP16 bits."""
    return np.ascontiguousarray(u16, dtype=np.uint16).view(np.float16).astype(np.float32)


def walsh_hadamard_ortho(n: int) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard matrix ``H_n`` (``H_n^T H_n = I_n``)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a positive power of 2, got {n}")
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(float(n))


def build_e8_codebook_256x8_numpy() -> np.ndarray:
    """Build canonical ``[256, 8]`` ``E_8`` codebook matching ``e8_build_codebook_256x8`` bit-for-bit."""
    table = np.zeros((256, 8), dtype=np.float32)
    idx = 0
    for a in range(8):
        for b in range(a + 1, 8):
            table[idx, a] = 1.0
            table[idx, b] = 1.0
            idx += 1
            table[idx, a] = 1.0
            table[idx, b] = -1.0
            idx += 1
    for mask6 in range(64):
        r = table[56 + mask6]
        r[0] = 0.5
        neg_cnt = 0
        for k in range(1, 7):
            is_neg = (mask6 >> (k - 1)) & 1
            r[k] = -0.5 if is_neg else 0.5
            neg_cnt += is_neg
        r[7] = -0.5 if (neg_cnt & 1) else 0.5
    table[120:240] = -table[0:120]
    return table


_NUMPY_CODEBOOK_256X8 = build_e8_codebook_256x8_numpy()


def _numpy_encode_octads_o1(x_octs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy ``O(1)`` Conway-Sloane nearest 240-root finder for ``(M, 8)`` octads."""
    # Exact dot product against 120 positive half-roots; max(|dot|) chooses antipodal half
    pos_roots = _NUMPY_CODEBOOK_256X8[:120].astype(np.float32)  # (120, 8)
    dots_120 = x_octs.astype(np.float32) @ pos_roots.T  # (M, 120)
    abs_dots = np.abs(dots_120)
    best_h = np.argmax(abs_dots, axis=1).astype(np.uint8)
    best_val = abs_dots[np.arange(x_octs.shape[0]), best_h]
    is_neg = dots_120[np.arange(x_octs.shape[0]), best_h] < 0.0
    codes = np.where(is_neg, (best_h.astype(np.uint16) + 120).astype(np.uint8), best_h)
    return codes, best_val


def _numpy_precompute_lut(q_rot: np.ndarray) -> np.ndarray:
    """Pure-NumPy ``W(E_8)`` 120-half-root antipodal ``[G, n_oct, 256]`` LUT builder."""
    qf = np.asarray(q_rot, dtype=np.float32)
    if qf.ndim == 1:
        qf = qf[None, :]
    G, d = qf.shape
    n_oct = d // 8
    q_oct = qf.reshape(G, n_oct, 8)
    lut = np.zeros((G, n_oct, 256), dtype=np.float32)
    half_dots = np.einsum("gbd,hd->gbh", q_oct, _NUMPY_CODEBOOK_256X8[:120])
    lut[:, :, :120] = half_dots
    lut[:, :, 120:240] = -half_dots
    return lut


class _C99E8Library:
    """Thin ``ctypes`` binding around auto-compiled ``e8_lut_kv_neon.c``."""

    def __init__(self, lib_path: Path) -> None:
        self.lib_path = Path(lib_path)
        self.lib = ctypes.CDLL(str(self.lib_path))
        self._bind()
        self.codebook_256x8 = np.zeros((256, 8), dtype=np.float32)
        self.lib.e8_build_codebook_256x8(
            self.codebook_256x8.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )

    def _bind(self) -> None:
        f_p = ctypes.POINTER(ctypes.c_float)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32 = ctypes.c_int32

        self.lib.e8_build_codebook_256x8.argtypes = [f_p]
        self.lib.e8_build_codebook_256x8.restype = None

        self.lib.e8_encode_1shell_batch.argtypes = [f_p, i32, i32, i32, i32, u8_p, u8_p, f_p]
        self.lib.e8_encode_1shell_batch.restype = None

        self.lib.e8_encode_2shell_batch.argtypes = [
            f_p, i32, i32, i32, u8_p, u8_p, u8_p, u8_p, f_p, f_p
        ]
        self.lib.e8_encode_2shell_batch.restype = None

        self.lib.e8_precompute_query_lut.argtypes = [f_p, i32, i32, f_p]
        self.lib.e8_precompute_query_lut.restype = None

        self.lib.e8_lut_qk_scores_1shell.argtypes = [
            f_p, f_p, u8_p, u8_p, f_p, i32, i32, i32, i32, i32, f_p
        ]
        self.lib.e8_lut_qk_scores_1shell.restype = None

        self.lib.e8_lut_qk_scores_two_axis.argtypes = [
            f_p, f_p, f_p, i8_p, i32, u8_p, u8_p, f_p, i32, i32, i32, i32, i32, f_p
        ]
        self.lib.e8_lut_qk_scores_two_axis.restype = None

        self.lib.e8_lut_qk_scores_2shell.argtypes = [
            f_p, f_p, u8_p, u8_p, u8_p, u8_p, f_p, f_p, i32, i32, i32, i32, i32, f_p
        ]
        self.lib.e8_lut_qk_scores_2shell.restype = None

        self.lib.e8_lut_pv_agg_1shell.argtypes = [
            f_p, u8_p, u8_p, f_p, i32, i32, i32, i32, f_p
        ]
        self.lib.e8_lut_pv_agg_1shell.restype = None


def cleanup_compiled_e8_lib() -> None:
    """Remove any runtime-compiled temporary C99 shared library."""
    global _ACTIVE_C_BACKEND, _COMPILED_LIB_PATH
    _ACTIVE_C_BACKEND = None
    if _COMPILED_LIB_PATH is not None and _COMPILED_LIB_PATH.exists():
        try:
            _COMPILED_LIB_PATH.unlink()
        except OSError:
            pass
    _COMPILED_LIB_PATH = None


atexit.register(cleanup_compiled_e8_lib)


def _try_get_c99_backend() -> Optional[_C99E8Library]:
    global _ACTIVE_C_BACKEND, _COMPILED_LIB_PATH
    if _ACTIVE_C_BACKEND is not None and _COMPILED_LIB_PATH is not None and _COMPILED_LIB_PATH.is_file():
        return _ACTIVE_C_BACKEND
    compiler = shutil.which("clang") or shutil.which("cc")
    if compiler is None or not _CSRC_PATH.is_file():
        return None
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out_path = Path(tempfile.gettempdir()) / f"libexact_partition_e8_{os.getpid()}{ext}"
    cmd = [compiler, "-O3", "-shared", "-fPIC"]
    if sys.platform == "darwin":
        cmd.extend(["-mcpu=native", "-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"])
    cmd.extend([str(_CSRC_PATH), "-o", str(out_path)])
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30.0)
        _COMPILED_LIB_PATH = out_path
        _ACTIVE_C_BACKEND = _C99E8Library(out_path)
        return _ACTIVE_C_BACKEND
    except Exception:
        if out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass
        return None


class E8LutBackend:
    """Unified C99 NEON + pure-NumPy fallback ``E_8`` 240-root encoder and zero-dequant LUT scorer."""

    def __init__(self, backend: Literal["auto", "c99", "numpy"] = "auto") -> None:
        if backend == "numpy":
            self._c99: Optional[_C99E8Library] = None
        elif backend == "c99":
            c_lib = _try_get_c99_backend()
            if c_lib is None:
                raise RuntimeError("Requested backend='c99', but clang compilation was unavailable.")
            self._c99 = c_lib
        else:
            self._c99 = _try_get_c99_backend()

    @property
    def uses_c99(self) -> bool:
        return self._c99 is not None

    @property
    def codebook_256x8(self) -> np.ndarray:
        return self._c99.codebook_256x8 if self._c99 is not None else _NUMPY_CODEBOOK_256X8

    def precompute_lut(self, q_rot: np.ndarray) -> np.ndarray:
        qf = np.ascontiguousarray(q_rot, dtype=np.float32)
        if qf.ndim == 1:
            qf = qf[None, :]
        if self._c99 is not None:
            G, d = qf.shape
            lut = np.empty((G, d // 8, 256), dtype=np.float32)
            self._c99.lib.e8_precompute_query_lut(
                qf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(G),
                int(d),
                lut.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return lut
        return _numpy_precompute_lut(qf)

    def encode_1shell(
        self,
        x_rot: np.ndarray,
        *,
        scale_block: int = 256,
        allow_zero_code: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xf = np.ascontiguousarray(x_rot, dtype=np.float32)
        T, d = xf.shape
        if d % 8 != 0:
            raise ValueError(f"d must be divisible by 8, got {d}")
        n_oct = d // 8
        n_sblk = (T + scale_block - 1) // scale_block

        if self._c99 is not None:
            codes = np.empty((T, n_oct), dtype=np.uint8)
            u8_scales = np.empty(T, dtype=np.uint8)
            blk_f32 = np.empty(n_sblk, dtype=np.float32)
            self._c99.lib.e8_encode_1shell_batch(
                xf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(T),
                int(d),
                int(scale_block),
                1 if allow_zero_code else 0,
                codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                u8_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                blk_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            blk_u16, _ = f32_to_fp16_bits(blk_f32)
            return codes, u8_scales, blk_u16

        # Exact pure-NumPy fallback
        flat_codes, flat_dots = _numpy_encode_octads_o1(xf.reshape(T * n_oct, 8))
        oct_codes = flat_codes.reshape(T, n_oct)
        oct_dots = flat_dots.reshape(T, n_oct)
        s = np.sum(oct_dots, axis=1) / (2.0 * float(n_oct))
        if allow_zero_code:
            for _ in range(2):
                act = oct_dots > s[:, None]
                cnt = np.sum(act, axis=1)
                s = np.where(cnt > 0, np.sum(np.where(act, oct_dots, 0.0), axis=1) / (2.0 * np.maximum(cnt, 1)), 0.0)
            act_final = (oct_dots > s[:, None]) & (s[:, None] > 1e-12)
            codes = np.where(act_final, oct_codes, np.uint8(240))
        else:
            codes = oct_codes
        raw_scales = np.maximum(s, 0.0).astype(np.float32)

        blk_f32 = np.zeros(n_sblk, dtype=np.float32)
        u8_scales = np.zeros(T, dtype=np.uint8)
        for sb in range(n_sblk):
            lo, hi = sb * scale_block, min(T, (sb + 1) * scale_block)
            smax = float(np.max(raw_scales[lo:hi])) if hi > lo else 0.0
            blk_f32[sb] = smax
            inv = (255.0 / smax) if smax > 1e-12 else 0.0
            u8_scales[lo:hi] = np.clip(np.rint(raw_scales[lo:hi] * inv), 0.0, 255.0).astype(np.uint8)
        blk_u16, _ = f32_to_fp16_bits(blk_f32)
        return codes, u8_scales, blk_u16

    def encode_2shell(
        self,
        x_rot: np.ndarray,
        *,
        scale_block: int = 256,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xf = np.ascontiguousarray(x_rot, dtype=np.float32)
        T, d = xf.shape
        n_oct = d // 8
        n_sblk = (T + scale_block - 1) // scale_block

        if self._c99 is not None:
            c1 = np.empty((T, n_oct), dtype=np.uint8)
            c2 = np.empty((T, n_oct), dtype=np.uint8)
            u1 = np.empty(T, dtype=np.uint8)
            u2 = np.empty(T, dtype=np.uint8)
            b1 = np.empty(n_sblk, dtype=np.float32)
            b2 = np.empty(n_sblk, dtype=np.float32)
            self._c99.lib.e8_encode_2shell_batch(
                xf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(T),
                int(d),
                int(scale_block),
                c1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                u1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                u2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            bu1, _ = f32_to_fp16_bits(b1)
            bu2, _ = f32_to_fp16_bits(b2)
            return c1, c2, u1, u2, bu1, bu2

        cb = _NUMPY_CODEBOOK_256X8
        fc1, fd1 = _numpy_encode_octads_o1(xf.reshape(T * n_oct, 8))
        c1 = fc1.reshape(T, n_oct)
        s1 = np.sum(fd1.reshape(T, n_oct), axis=1) / (2.0 * float(n_oct))
        r1_vec = cb[c1].reshape(T, d)
        resid = xf - s1[:, None] * r1_vec
        fc2, fd2 = _numpy_encode_octads_o1(resid.reshape(T * n_oct, 8))
        c2 = fc2.reshape(T, n_oct)
        r2_vec = cb[c2].reshape(T, d)

        g11 = 2.0 * float(n_oct)
        g22 = 2.0 * float(n_oct)
        g12 = np.sum(r1_vec * r2_vec, axis=1)
        rhs1 = np.sum(xf * r1_vec, axis=1)
        rhs2 = np.sum(xf * r2_vec, axis=1)
        det = g11 * g22 - g12 * g12
        fallback_s2 = np.sum(fd2.reshape(T, n_oct), axis=1) / (2.0 * float(n_oct))
        safe_det = np.where(det > 1e-6, det, 1.0)
        ns1 = (g22 * rhs1 - g12 * rhs2) / safe_det
        ns2 = (-g12 * rhs1 + g11 * rhs2) / safe_det
        ok = (det > 1e-6) & (ns1 >= 0.0) & (ns2 >= 0.0)
        s1_raw = np.maximum(np.where(ok, ns1, s1), 0.0).astype(np.float32)
        s2_raw = np.maximum(np.where(ok, ns2, fallback_s2), 0.0).astype(np.float32)

        b1 = np.zeros(n_sblk, dtype=np.float32)
        b2 = np.zeros(n_sblk, dtype=np.float32)
        u1 = np.zeros(T, dtype=np.uint8)
        u2 = np.zeros(T, dtype=np.uint8)
        for sb in range(n_sblk):
            lo, hi = sb * scale_block, min(T, (sb + 1) * scale_block)
            m1 = float(np.max(s1_raw[lo:hi])) if hi > lo else 0.0
            m2 = float(np.max(s2_raw[lo:hi])) if hi > lo else 0.0
            b1[sb], b2[sb] = m1, m2
            u1[lo:hi] = np.clip(np.rint(s1_raw[lo:hi] * (255.0 / m1 if m1 > 1e-12 else 0.0)), 0.0, 255.0).astype(np.uint8)
            u2[lo:hi] = np.clip(np.rint(s2_raw[lo:hi] * (255.0 / m2 if m2 > 1e-12 else 0.0)), 0.0, 255.0).astype(np.uint8)
        bu1, _ = f32_to_fp16_bits(b1)
        bu2, _ = f32_to_fp16_bits(b2)
        return c1, c2, u1, u2, bu1, bu2

    def score_1shell(
        self,
        q_rot: np.ndarray,
        base_offsets: np.ndarray,
        codes_u8: np.ndarray,
        scales_u8: np.ndarray,
        blk_scales_f32: np.ndarray,
        *,
        scale_block: int = 256,
        n_threads: int = 2,
    ) -> np.ndarray:
        qf = np.ascontiguousarray(q_rot, dtype=np.float32)
        if qf.ndim == 1:
            qf = qf[None, :]
        G, d = qf.shape
        T = int(codes_u8.shape[0])
        bf = np.ascontiguousarray(base_offsets, dtype=np.float32)

        if self._c99 is not None:
            scores = np.empty((G, T), dtype=np.float32)
            self._c99.lib.e8_lut_qk_scores_1shell(
                qf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                bf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                codes_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                scales_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                blk_scales_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(scale_block),
                int(G),
                int(T),
                int(d),
                int(n_threads),
                scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return scores

        lut = _numpy_precompute_lut(qf)  # (G, n_oct, 256)
        n_oct = d // 8
        b_idx = np.arange(n_oct)[:, None]
        # Gather lut[:, b, codes_u8[t, b]] -> (G, n_oct, T), sum over n_oct
        gathered = lut[:, b_idx, codes_u8.T]  # (G, n_oct, T)
        raw_dots = np.sum(gathered, axis=1)  # (G, T)
        tok_scales = blk_scales_f32[np.arange(T) // scale_block] * (scales_u8.astype(np.float32) / 255.0)
        return (bf[:, None] + raw_dots * tok_scales[None, :]).astype(np.float32)

    def score_2shell(
        self,
        q_rot: np.ndarray,
        base_offsets: np.ndarray,
        codes1_u8: np.ndarray,
        codes2_u8: np.ndarray,
        scales1_u8: np.ndarray,
        scales2_u8: np.ndarray,
        blk_scales1_f32: np.ndarray,
        blk_scales2_f32: np.ndarray,
        *,
        scale_block: int = 256,
        n_threads: int = 2,
    ) -> np.ndarray:
        qf = np.ascontiguousarray(q_rot, dtype=np.float32)
        if qf.ndim == 1:
            qf = qf[None, :]
        if self._c99 is not None:
            G, d = qf.shape
            T = int(codes1_u8.shape[0])
            bf = np.ascontiguousarray(base_offsets, dtype=np.float32)
            scores = np.empty((G, T), dtype=np.float32)
            self._c99.lib.e8_lut_qk_scores_2shell(
                qf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                bf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                codes1_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                codes2_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                scales1_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                scales2_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                blk_scales1_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                blk_scales2_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(scale_block),
                int(G),
                int(T),
                int(d),
                int(n_threads),
                scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return scores
        s1 = self.score_1shell(
            qf, base_offsets, codes1_u8, scales1_u8, blk_scales1_f32, scale_block=scale_block, n_threads=n_threads
        )
        zero_base = np.zeros_like(base_offsets, dtype=np.float32)
        s2 = self.score_1shell(
            qf, zero_base, codes2_u8, scales2_u8, blk_scales2_f32, scale_block=scale_block, n_threads=n_threads
        )
        return s1 + s2

    def score_two_axis(
        self,
        q_rot: np.ndarray,
        base_offsets: np.ndarray,
        q_spine_scaled: np.ndarray,
        spine_codes_i8: np.ndarray,
        codes_u8: np.ndarray,
        scales_u8: np.ndarray,
        blk_scales_f32: np.ndarray,
        *,
        scale_block: int = 256,
        n_threads: int = 2,
    ) -> np.ndarray:
        qf = np.ascontiguousarray(q_rot, dtype=np.float32)
        if qf.ndim == 1:
            qf = qf[None, :]
        G, d = qf.shape
        T, r = int(spine_codes_i8.shape[0]), int(spine_codes_i8.shape[1])
        bf = np.ascontiguousarray(base_offsets, dtype=np.float32)
        qsp = np.ascontiguousarray(q_spine_scaled, dtype=np.float32)

        if self._c99 is not None:
            scores = np.empty((G, T), dtype=np.float32)
            self._c99.lib.e8_lut_qk_scores_two_axis(
                qf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                bf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                qsp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                spine_codes_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(r),
                codes_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                scales_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                blk_scales_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(scale_block),
                int(G),
                int(T),
                int(d),
                int(n_threads),
                scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return scores

        e8_part = self.score_1shell(
            qf, bf, codes_u8, scales_u8, blk_scales_f32, scale_block=scale_block, n_threads=n_threads
        )
        spine_part = qsp @ spine_codes_i8.astype(np.float32).T
        return (e8_part + spine_part).astype(np.float32)

    def aggregate_values_1shell(
        self,
        probs: np.ndarray,
        v_codes_u8: np.ndarray,
        v_scales_u8: np.ndarray,
        v_blk_scales_f32: np.ndarray,
        *,
        scale_block: int = 256,
        d: int = 128,
    ) -> np.ndarray:
        pf = np.ascontiguousarray(probs, dtype=np.float32)
        if pf.ndim == 1:
            pf = pf[None, :]
        G, T = pf.shape
        if self._c99 is not None:
            out_rot = np.empty((G, d), dtype=np.float32)
            self._c99.lib.e8_lut_pv_agg_1shell(
                pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_codes_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                v_scales_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                v_blk_scales_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(scale_block),
                int(G),
                int(T),
                int(d),
                out_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return out_rot

        n_oct = d // 8
        v_sc = v_blk_scales_f32[np.arange(T) // scale_block] * (v_scales_u8.astype(np.float32) / 255.0)
        cb = _NUMPY_CODEBOOK_256X8
        out_rot = np.zeros((G, n_oct, 8), dtype=np.float32)
        for g in range(G):
            alpha = pf[g] * v_sc
            for b in range(n_oct):
                hist = np.bincount(v_codes_u8[:, b], weights=alpha, minlength=256).astype(np.float32)
                net_w = hist[:120] - hist[120:240]
                out_rot[g, b] = net_w @ cb[:120]
        return out_rot.reshape(G, d)


class ComplexLinearRoPEHadamard:
    """``det = +1`` complex-linear orthogonal Block-Hadamard ``U in SO(d)`` respecting RoPE/NoPE."""

    def __init__(
        self,
        head_dim: int,
        rot_dim: int,
        thetas: Optional[np.ndarray] = None,
        *,
        block_size: int = 16,
        nope_block: int = 64,
        max_rot_planes_per_block: int = 4,
        exact_all_pos_commutation: bool = False,
        seed: int = 2029,
    ) -> None:
        if head_dim <= 0 or head_dim % 8 != 0 or rot_dim < 0 or rot_dim > head_dim or rot_dim % 2 != 0:
            raise ValueError(f"Invalid head_dim={head_dim}, rot_dim={rot_dim}")
        self.head_dim = int(head_dim)
        self.rot_dim = int(rot_dim)
        self.block_size = int(block_size)
        self.U = self._build_matrix(
            head_dim,
            rot_dim,
            thetas,
            block_size=block_size,
            nope_block=nope_block,
            max_rot_planes_per_block=max_rot_planes_per_block,
            exact_all_pos_commutation=exact_all_pos_commutation,
            seed=seed,
        )

    @staticmethod
    def _build_matrix(
        head_dim: int,
        rot_dim: int,
        thetas: Optional[np.ndarray],
        *,
        block_size: int,
        nope_block: int,
        max_rot_planes_per_block: int,
        exact_all_pos_commutation: bool,
        seed: int,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        U = np.zeros((head_dim, head_dim), dtype=np.float64)
        inv_rt2 = 1.0 / math.sqrt(2.0)

        def fill_rotary_span(p_lo: int, p_hi: int, max_r: int) -> None:
            p_cur = p_lo
            while p_cur < p_hi:
                rem = p_hi - p_cur
                r = min(max_r, 1 << (rem.bit_length() - 1))
                while r > rem:
                    r //= 2
                H_r = walsh_hadamard_ortho(r)
                H_kron = np.kron(H_r, np.eye(2, dtype=np.float64))
                R_diag = np.zeros((2 * r, 2 * r), dtype=np.float64)
                for j in range(r):
                    cj = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
                    sj = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
                    R_diag[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = inv_rt2 * np.array(
                        [[cj, -sj], [sj, cj]], dtype=np.float64
                    )
                U[2 * p_cur : 2 * (p_cur + r), 2 * p_cur : 2 * (p_cur + r)] = H_kron @ R_diag
                p_cur += r

        n_planes = rot_dim // 2
        if n_planes > 0:
            if exact_all_pos_commutation:
                fill_rotary_span(0, n_planes, 1)
            elif thetas is not None:
                th = np.asarray(thetas[:n_planes], dtype=np.float64)
                low_mask = (th * float(max(block_size - 1, 0))) < (0.5 * math.pi)
                p_idx = 0
                while p_idx < n_planes:
                    end_idx = p_idx + 1
                    while end_idx < n_planes and bool(low_mask[end_idx]) == bool(low_mask[p_idx]):
                        end_idx += 1
                    fill_rotary_span(p_idx, end_idx, max_rot_planes_per_block)
                    p_idx = end_idx
            else:
                fill_rotary_span(0, n_planes, max_rot_planes_per_block)

        cur = rot_dim
        while cur < head_dim:
            rem = head_dim - cur
            b = min(nope_block, 1 << (rem.bit_length() - 1))
            while b > rem:
                b //= 2
            H_b = walsh_hadamard_ortho(b)
            signs = np.where(rng.integers(0, 2, size=b) == 0, -1.0, 1.0)
            det_hb = -1.0 if b == 2 else 1.0
            if float(np.prod(signs)) * det_hb < 0.0:
                signs[-1] = -signs[-1]
            U[cur : cur + b, cur : cur + b] = H_b * signs[None, :]
            cur += b

        return U

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.U.T

    def inverse(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64) @ self.U


@dataclass
class AlgebraicE8VectorArchive:
    """Physically byte-packed 1-Shell (`15.5x`) or 2-Shell (`7.8x`) ``E_8`` archive."""

    T: int
    d: int
    n_shells: int
    scale_block: int
    mean_u16: np.ndarray
    codes1_u8: np.ndarray
    scales1_u8: np.ndarray
    blk_scales1_u16: np.ndarray
    codes2_u8: Optional[np.ndarray] = None
    scales2_u8: Optional[np.ndarray] = None
    blk_scales2_u16: Optional[np.ndarray] = None

    def packed_bytes(self) -> int:
        b = (
            int(self.mean_u16.nbytes)
            + int(self.codes1_u8.nbytes)
            + int(self.scales1_u8.nbytes)
            + int(self.blk_scales1_u16.nbytes)
        )
        if self.n_shells >= 2:
            assert self.codes2_u8 is not None and self.scales2_u8 is not None and self.blk_scales2_u16 is not None
            b += int(self.codes2_u8.nbytes) + int(self.scales2_u8.nbytes) + int(self.blk_scales2_u16.nbytes)
        return b

    @classmethod
    def compress(
        cls,
        mat: np.ndarray,
        hadamard: ComplexLinearRoPEHadamard,
        *,
        n_shells: int = 1,
        scale_block: int = 256,
        allow_zero_code: bool = True,
        backend: Optional[E8LutBackend] = None,
    ) -> "AlgebraicE8VectorArchive":
        eng = backend or E8LutBackend("auto")
        xf = np.asarray(mat, dtype=np.float64)
        T, d = xf.shape
        mean_u16, mean_f32 = f32_to_fp16_bits(np.mean(xf, axis=0).astype(np.float32))
        centered = xf - mean_f32.astype(np.float64)[None, :]
        x_rot = hadamard.forward(centered).astype(np.float32)

        if n_shells == 1:
            c1, s1_u8, b1_u16 = eng.encode_1shell(x_rot, scale_block=scale_block, allow_zero_code=allow_zero_code)
            return cls(T, d, 1, scale_block, mean_u16, c1, s1_u8, b1_u16)
        if n_shells == 2:
            c1, c2, u1, u2, b1, b2 = eng.encode_2shell(x_rot, scale_block=scale_block)
            return cls(T, d, 2, scale_block, mean_u16, c1, u1, b1, c2, u2, b2)
        raise ValueError(f"Unsupported n_shells={n_shells}")

    def reconstruct(
        self,
        hadamard: ComplexLinearRoPEHadamard,
        *,
        indices: Optional[Sequence[int] | np.ndarray] = None,
        backend: Optional[E8LutBackend] = None,
    ) -> np.ndarray:
        eng = backend or E8LutBackend("auto")
        cb = eng.codebook_256x8
        mean_f = fp16_bits_to_f32(self.mean_u16).astype(np.float64)
        b1_f = fp16_bits_to_f32(self.blk_scales1_u16)

        if indices is None:
            idx_arr = np.arange(self.T, dtype=np.int64)
            c1, u1 = self.codes1_u8, self.scales1_u8
        else:
            idx_arr = np.asarray(indices, dtype=np.int64)
            c1, u1 = self.codes1_u8[idx_arr], self.scales1_u8[idx_arr]

        s1 = b1_f[idx_arr // self.scale_block] * (u1.astype(np.float32) / 255.0)
        rot_rec = (cb[c1] * s1[:, None, None]).reshape(idx_arr.shape[0], self.d).astype(np.float64)

        if self.n_shells >= 2:
            assert self.codes2_u8 is not None and self.scales2_u8 is not None and self.blk_scales2_u16 is not None
            b2_f = fp16_bits_to_f32(self.blk_scales2_u16)
            c2 = self.codes2_u8 if indices is None else self.codes2_u8[idx_arr]
            u2 = self.scales2_u8 if indices is None else self.scales2_u8[idx_arr]
            s2 = b2_f[idx_arr // self.scale_block] * (u2.astype(np.float32) / 255.0)
            rot_rec = rot_rec + (cb[c2] * s2[:, None, None]).reshape(idx_arr.shape[0], self.d).astype(np.float64)

        return hadamard.inverse(rot_rec) + mean_f[None, :]

    def score_queries_lut(
        self,
        q_mat: np.ndarray,
        hadamard: ComplexLinearRoPEHadamard,
        *,
        n_threads: int = 2,
        backend: Optional[E8LutBackend] = None,
    ) -> np.ndarray:
        eng = backend or E8LutBackend("auto")
        qf = np.asarray(q_mat, dtype=np.float64)
        if qf.ndim == 1:
            qf = qf[None, :]
        mean_f = fp16_bits_to_f32(self.mean_u16).astype(np.float64)
        base_offsets = (qf @ mean_f).astype(np.float32)
        q_rot = hadamard.forward(qf).astype(np.float32)
        b1_f = fp16_bits_to_f32(self.blk_scales1_u16)
        if self.n_shells == 1:
            return eng.score_1shell(
                q_rot, base_offsets, self.codes1_u8, self.scales1_u8, b1_f, scale_block=self.scale_block, n_threads=n_threads
            )
        assert self.codes2_u8 is not None and self.scales2_u8 is not None and self.blk_scales2_u16 is not None
        b2_f = fp16_bits_to_f32(self.blk_scales2_u16)
        return eng.score_2shell(
            q_rot,
            base_offsets,
            self.codes1_u8,
            self.codes2_u8,
            self.scales1_u8,
            self.scales2_u8,
            b1_f,
            b2_f,
            scale_block=self.scale_block,
            n_threads=n_threads,
        )

    def aggregate_values_lut(
        self,
        probs: np.ndarray,
        hadamard: ComplexLinearRoPEHadamard,
        *,
        backend: Optional[E8LutBackend] = None,
    ) -> np.ndarray:
        eng = backend or E8LutBackend("auto")
        if self.n_shells != 1:
            return np.asarray(probs, dtype=np.float64) @ self.reconstruct(hadamard, backend=eng)
        b1_f = fp16_bits_to_f32(self.blk_scales1_u16)
        out_rot = eng.aggregate_values_1shell(
            probs, self.codes1_u8, self.scales1_u8, b1_f, scale_block=self.scale_block, d=self.d
        )
        mean_f = fp16_bits_to_f32(self.mean_u16).astype(np.float64)
        p_sum = np.sum(np.asarray(probs, dtype=np.float64), axis=1, keepdims=True)
        return hadamard.inverse(out_rot.astype(np.float64)) + p_sum * mean_f[None, :]


@dataclass
class TwoAxisE8VectorArchive:
    """Physically byte-packed Two-Axis KV Archive: Rank-``r`` ``INT8`` Spine + ``1-Shell E_8`` Residual (`12.3x`)."""

    rank: int
    basis_scaled_u16: np.ndarray
    spine_codes_i8: np.ndarray
    residual_e8: AlgebraicE8VectorArchive

    def packed_bytes(self) -> int:
        return int(self.basis_scaled_u16.nbytes) + int(self.spine_codes_i8.nbytes) + self.residual_e8.packed_bytes()

    @classmethod
    def compress(
        cls,
        mat: np.ndarray,
        hadamard: ComplexLinearRoPEHadamard,
        *,
        rank: int = 8,
        scale_block: int = 256,
        max_svd_samples: int = 2048,
        backend: Optional[E8LutBackend] = None,
    ) -> "TwoAxisE8VectorArchive":
        xf = np.asarray(mat, dtype=np.float64)
        T, d = xf.shape
        r = min(max(1, int(rank)), min(T, d))
        mu = np.mean(xf, axis=0, keepdims=True)
        xc = xf - mu

        sub = xc[:: max(1, T // max_svd_samples)] if T > max_svd_samples else xc
        _, _, vt = np.linalg.svd(sub, full_matrices=False)
        B_r = vt[:r]

        proj_scores = xc @ B_r.T
        col_amax = np.maximum(np.max(np.abs(proj_scores), axis=0), 1e-8)
        col_step = col_amax / 127.0
        basis_scaled_u16, basis_scaled_f32 = f32_to_fp16_bits((B_r * col_step[:, None]).astype(np.float32))
        q_i8 = np.ascontiguousarray(np.clip(np.round(proj_scores / col_step[None, :]), -127.0, 127.0).astype(np.int8))
        spine_rec = q_i8.astype(np.float64) @ basis_scaled_f32.astype(np.float64)
        resid_e8 = AlgebraicE8VectorArchive.compress(
            xf - spine_rec,
            hadamard,
            n_shells=1,
            scale_block=scale_block,
            allow_zero_code=True,
            backend=backend,
        )
        return cls(r, basis_scaled_u16, q_i8, resid_e8)

    def reconstruct(
        self,
        hadamard: ComplexLinearRoPEHadamard,
        *,
        indices: Optional[Sequence[int] | np.ndarray] = None,
        backend: Optional[E8LutBackend] = None,
    ) -> np.ndarray:
        basis_f = fp16_bits_to_f32(self.basis_scaled_u16).astype(np.float64)
        sp = self.spine_codes_i8 if indices is None else self.spine_codes_i8[np.asarray(indices, dtype=np.int64)]
        return sp.astype(np.float64) @ basis_f + self.residual_e8.reconstruct(hadamard, indices=indices, backend=backend)

    def score_queries_lut(
        self,
        q_mat: np.ndarray,
        hadamard: ComplexLinearRoPEHadamard,
        *,
        n_threads: int = 2,
        backend: Optional[E8LutBackend] = None,
    ) -> np.ndarray:
        eng = backend or E8LutBackend("auto")
        qf = np.asarray(q_mat, dtype=np.float64)
        if qf.ndim == 1:
            qf = qf[None, :]
        basis_f = fp16_bits_to_f32(self.basis_scaled_u16)
        q_spine_scaled = (qf.astype(np.float32) @ basis_f.T).astype(np.float32)
        mean_f = fp16_bits_to_f32(self.residual_e8.mean_u16).astype(np.float64)
        base_offsets = (qf @ mean_f).astype(np.float32)
        q_rot = hadamard.forward(qf).astype(np.float32)
        b1_f = fp16_bits_to_f32(self.residual_e8.blk_scales1_u16)
        return eng.score_two_axis(
            q_rot,
            base_offsets,
            q_spine_scaled,
            self.spine_codes_i8,
            self.residual_e8.codes1_u8,
            self.residual_e8.scales1_u8,
            b1_f,
            scale_block=self.residual_e8.scale_block,
            n_threads=n_threads,
        )


class AlgebraicE8KVCache:
    """High-level RoPE-commuting ``E_8`` Lattice KV Cache with Zero-Dequant 240-Root LUT Attention.

    Supports:
      - ``mode="1shell"``: ``> 15.0x`` physical compression vs. FP16 (`d = 128..256`),
      - ``mode="two_axis"``: ``~12.1x-12.5x`` physical compression (Rank-``r`` ``INT8`` Spine + ``1-Shell E_8``),
      - ``mode="2shell"``: ``~7.5x-7.8x`` physical compression (2-shell Cramer-refit ``E_8``).
    """

    def __init__(
        self,
        head_dim: int,
        rot_dim: Optional[int] = None,
        *,
        mode: E8Mode = "1shell",
        spine_rank: Optional[int] = None,
        scale_block: int = 256,
        rope_base: float = 10000.0,
        block_size: int = 16,
        backend: Literal["auto", "c99", "numpy"] = "auto",
        n_threads: int = 2,
        seed: int = 2029,
    ) -> None:
        self.head_dim = int(head_dim)
        self.rot_dim = self.head_dim if rot_dim is None else int(rot_dim)
        self.mode: E8Mode = mode
        self.spine_rank = max(4, self.head_dim // 32) if spine_rank is None else int(spine_rank)
        self.scale_block = int(scale_block)
        self.thetas = make_rope_thetas(self.head_dim, base=rope_base, rope_dims=self.rot_dim)
        self.hadamard = ComplexLinearRoPEHadamard(
            self.head_dim, self.rot_dim, self.thetas, block_size=block_size, seed=seed
        )
        self.backend = E8LutBackend(backend)
        self.n_threads = max(1, min(2, int(n_threads)))

        self._k_archive: Optional[AlgebraicE8VectorArchive | TwoAxisE8VectorArchive] = None
        self._v_archive: Optional[AlgebraicE8VectorArchive | TwoAxisE8VectorArchive] = None
        self._seq_len: int = 0

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def _compress_one(self, mat: np.ndarray) -> AlgebraicE8VectorArchive | TwoAxisE8VectorArchive:
        if self.mode == "1shell":
            return AlgebraicE8VectorArchive.compress(
                mat, self.hadamard, n_shells=1, scale_block=self.scale_block, backend=self.backend
            )
        if self.mode == "2shell":
            return AlgebraicE8VectorArchive.compress(
                mat, self.hadamard, n_shells=2, scale_block=self.scale_block, backend=self.backend
            )
        if self.mode == "two_axis":
            return TwoAxisE8VectorArchive.compress(
                mat,
                self.hadamard,
                rank=self.spine_rank,
                scale_block=self.scale_block,
                backend=self.backend,
            )
        raise ValueError(f"Unknown mode={self.mode}")

    def append(
        self,
        k_seq: np.ndarray,
        v_seq: np.ndarray,
        *,
        apply_post_rope: bool = False,
    ) -> None:
        """Encode and append ``k_seq, v_seq`` of shape ``(T_new, head_dim)``."""
        kf = np.asarray(k_seq, dtype=np.float64)
        vf = np.asarray(v_seq, dtype=np.float64)
        if kf.ndim == 1:
            kf = kf[None, :]
            vf = vf[None, :]
        if kf.shape != vf.shape or kf.shape[1] != self.head_dim:
            raise ValueError(f"Expected matching (T, {self.head_dim}) arrays, got {kf.shape} vs {vf.shape}")

        if apply_post_rope and self.rot_dim > 0:
            pos = np.arange(self._seq_len, self._seq_len + kf.shape[0], dtype=np.float64)
            kf = apply_rope(kf, pos, self.thetas)

        if self._k_archive is not None and self._v_archive is not None:
            k_prev = self._k_archive.reconstruct(self.hadamard, backend=self.backend)
            v_prev = self._v_archive.reconstruct(self.hadamard, backend=self.backend)
            kf = np.concatenate([k_prev, kf], axis=0)
            vf = np.concatenate([v_prev, vf], axis=0)

        self._k_archive = self._compress_one(kf)
        self._v_archive = self._compress_one(vf)
        self._seq_len = int(kf.shape[0])

    def packed_bytes(self) -> int:
        if self._k_archive is None or self._v_archive is None:
            return 0
        return self._k_archive.packed_bytes() + self._v_archive.packed_bytes()

    def fp16_reference_bytes(self) -> int:
        return 2 * 2 * self._seq_len * self.head_dim

    def compression_ratio_vs_fp16(self) -> float:
        pb = self.packed_bytes()
        return (float(self.fp16_reference_bytes()) / float(pb)) if pb > 0 else 0.0

    def score_qk(self, q_group: np.ndarray, *, apply_query_rope: bool = False) -> np.ndarray:
        """Compute zero-dequant LUT scores ``(G, T) = (q_group @ K_hat^T) / sqrt(head_dim)``."""
        if self._k_archive is None:
            raise RuntimeError("AlgebraicE8KVCache is empty.")
        qf = np.asarray(q_group, dtype=np.float64)
        if qf.ndim == 1:
            qf = qf[None, :]
        if apply_query_rope and self.rot_dim > 0:
            qf = apply_rope(qf, np.full((qf.shape[0],), float(self._seq_len - 1)), self.thetas)
        raw = self._k_archive.score_queries_lut(
            qf, self.hadamard, n_threads=self.n_threads, backend=self.backend
        )
        return raw / math.sqrt(float(self.head_dim))

    def attend(self, q_group: np.ndarray, *, apply_query_rope: bool = False) -> np.ndarray:
        """Compute zero-dequant LUT attention output ``(G, head_dim)``."""
        if self._v_archive is None:
            raise RuntimeError("AlgebraicE8KVCache is empty.")
        logits = self.score_qk(q_group, apply_query_rope=apply_query_rope).astype(np.float64)
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        if isinstance(self._v_archive, AlgebraicE8VectorArchive):
            return self._v_archive.aggregate_values_lut(probs, self.hadamard, backend=self.backend)
        return probs @ self._v_archive.reconstruct(self.hadamard, backend=self.backend)
