"""exact-partition-kv: Standalone MIT-licensed exact-partition KV caching,
RoPE-commuting 15x E8 lattice LUT attention, and certified large-vocabulary softmax.
"""

from __future__ import annotations

from .algebraic_e8 import (
    AlgebraicE8KVCache,
    AlgebraicE8VectorArchive,
    ComplexLinearRoPEHadamard,
    E8LutBackend,
    E8Mode,
    TwoAxisE8VectorArchive,
    build_e8_codebook_256x8_numpy,
    cleanup_compiled_e8_lib,
)
from .dyadic_kv import (
    AdditiveStats,
    AttentionDiagnostics,
    BackgroundMode,
    ChanBlockStats,
    DyadicBucket,
    ExactPartitionKVCache,
    HFExactPartitionCache,
    LRUStepDiagnostics,
    PrimalDualLRUController,
    apply_frequency_respecting_block_hadamard,
    apply_rope,
    dirichlet_kernels,
    exact_dense_rope_attention,
    gqa_shared_private_route,
    log_i0_fast,
    make_rope_thetas,
    xnor_popcount_scores,
)
from .vocab_softmax import (
    CertifiedTop1Result,
    CertifiedVocabSoftmax,
    PartitionEstimateResult,
    SpeculativeVerifyResult,
    VocabPartitionMode,
    bennett_bounded_variance_cgf,
    right_truncated_normal_cgf,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AdditiveStats",
    "AlgebraicE8KVCache",
    "AlgebraicE8VectorArchive",
    "AttentionDiagnostics",
    "BackgroundMode",
    "CertifiedTop1Result",
    "CertifiedVocabSoftmax",
    "ChanBlockStats",
    "ComplexLinearRoPEHadamard",
    "DyadicBucket",
    "E8LutBackend",
    "E8Mode",
    "ExactPartitionKVCache",
    "HFExactPartitionCache",
    "LRUStepDiagnostics",
    "PartitionEstimateResult",
    "PrimalDualLRUController",
    "SpeculativeVerifyResult",
    "TwoAxisE8VectorArchive",
    "VocabPartitionMode",
    "apply_frequency_respecting_block_hadamard",
    "apply_rope",
    "bennett_bounded_variance_cgf",
    "build_e8_codebook_256x8_numpy",
    "cleanup_compiled_e8_lib",
    "dirichlet_kernels",
    "exact_dense_rope_attention",
    "gqa_shared_private_route",
    "log_i0_fast",
    "make_rope_thetas",
    "right_truncated_normal_cgf",
    "xnor_popcount_scores",
]
