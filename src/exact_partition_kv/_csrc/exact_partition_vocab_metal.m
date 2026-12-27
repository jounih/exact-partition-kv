/*
 * exact_partition_vocab_metal.m
 * =============================
 * MIT License — Copyright (c) 2026 Jouni Helminen.
 *
 * Native Fused Single-Command-Buffer Apple Silicon Metal Megakernel for Certified
 * Exact-Partition Large-Vocabulary Softmax (`Top-1`, `I/M-Sandwich log Z`, and
 * Lossless Speculative-Draft Verification via Inverse-Chan `diamond^{-1}`).
 *
 * Architecture:
 *   Executes the entire certified exact-partition vocabulary pipeline inside ONE
 *   single `MTLCommandBuffer` + ONE single `MTLComputeCommandEncoder` (zero
 *   mid-pipeline CPU-GPU synchronization stalls):
 *     1. Parallel SRAM-cached `P_sub^T` band projection + band norm reduction.
 *     2. Multi-query (`B = 1..8`) weight-reusing page centroid & `uint2` 4-packed
 *        coalesced `(C, r_sub, B_V)` `BF16` principal sketch pass with 3-band
 *        Pythagorean Cauchy-Schwarz + Gram-Bennett / Right-Truncated Normal CGFs.
 *     3. Parallel 8-token exact full-D seed evaluation + threadgroup-SRAM
 *        surviving-page compaction / 30-step register binary-search Top-K selection.
 *     4. Grid-stride `simdgroup` (`uint4` `BF16 -> FP32` or `float4` `FP32`) sparse
 *        gather-GEMV with per-token Cauchy-Schwarz pruning, plus GPU-predicated
 *        multi-wave anytime / Inverse-Chan `diamond^{-1}` speculative drill-down.
 *     5. Reference Native Metal Dense `[V, D]` `simdgroup` GEMV + LSE baseline
 *        sharing the exact same row dot-product accumulator for bit-identical parity.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPV_MAX_BATCH  16u
#define EPV_SPARSE_TGS 96u
#define EPV_DENSE_TGS  256u

typedef struct {
    uint32_t V;
    uint32_t D;
    uint32_t C;
    uint32_t B_V;
    uint32_t r_sub;
    uint32_t r_cov;
    uint32_t n_tri;
    uint32_t B;
    uint32_t mode;            /* 0 = sparse_drop, 1 = i_proj, 2 = m_proj, 3 = anytime_im */
    uint32_t top_k_pages;
    uint32_t max_pages;
    uint32_t step_pages;
    float    inv_T;
    float    ieee_eps;
    float    rel_tol;
    float    tie_eps;
} EpvParams;

/* ============================================================================
 * Embedded Metal Shading Language (MSL) Megakernel Body
 *   Prepended at runtime with:
 *     #define EPV_SH_D   <threadgroup_h_capacity>u
 *     #define EPV_PPT    <pages_per_thread_in_256t_tg>u
 *     #define EPV_W_BF16 <1 for BF16 uint16 weights, 0 for FP32 float weights>
 * ============================================================================ */

static NSString *const kEpvMetalShaderBody = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct EpvParams {\n"
"    uint  V;\n"
"    uint  D;\n"
"    uint  C;\n"
"    uint  B_V;\n"
"    uint  r_sub;\n"
"    uint  r_cov;\n"
"    uint  n_tri;\n"
"    uint  B;\n"
"    uint  mode;\n"
"    uint  top_k_pages;\n"
"    uint  max_pages;\n"
"    uint  step_pages;\n"
"    float inv_T;\n"
"    float ieee_eps;\n"
"    float rel_tol;\n"
"    float tie_eps;\n"
"};\n"
"\n"
"inline float bf16_lo_to_f32(uint packed32) {\n"
"    return as_type<float>(packed32 << 16);\n"
"}\n"
"\n"
"inline float bf16_hi_to_f32(uint packed32) {\n"
"    return as_type<float>(packed32 & 0xFFFF0000u);\n"
"}\n"
"\n"
"inline float logaddexp_f32(float a, float b) {\n"
"    if (a == -INFINITY) return b;\n"
"    if (b == -INFINITY) return a;\n"
"    float m = max(a, b);\n"
"    if (m == INFINITY) return INFINITY;\n"
"    return m + log(exp(a - m) + exp(b - m));\n"
"}\n"
"\n"
"/* Pure-MSL log Phi(z) accurate to < 2e-7 across (-inf, +inf) with zero loops */\n"
"inline float log_ndtr_msl(float z) {\n"
"    if (z >= 0.0f) {\n"
"        float x = z * 0.7071067811865475f;\n"
"        float t = 1.0f / (1.0f + 0.3275911f * x);\n"
"        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));\n"
"        float u = -0.5f * poly * exp(-x * x);\n"
"        if (u > -1e-4f) {\n"
"            return u * (1.0f - 0.5f * u + 0.33333333f * u * u);\n"
"        }\n"
"        return log(max(1.0f + u, 1e-38f));\n"
"    }\n"
"    if (z >= -3.5f) {\n"
"        float x = -z * 0.7071067811865475f;\n"
"        float t = 1.0f / (1.0f + 0.3275911f * x);\n"
"        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));\n"
"        return -x * x + log(max(0.5f * poly, 1e-38f));\n"
"    }\n"
"    float a = -z;\n"
"    float a2 = a * a;\n"
"    float num = a * (((((a2 + 55.0f) * a2 + 990.0f) * a2 + 6930.0f) * a2 + 17325.0f) * a2 + 10395.0f);\n"
"    float den = ((((a2 + 54.0f) * a2 + 938.0f) * a2 + 6090.0f) * a2 + 12645.0f) * a2 + 3840.0f;\n"
"    return -0.5f * a2 - 0.9189385332046727f - log(num / den);\n"
"}\n"
"\n"
"inline float bennett_cgf_msl(float var_ub, float bound_b) {\n"
"    float b = max(bound_b, 0.0f);\n"
"    if (b <= 1e-9f) return 0.0f;\n"
"    float b2 = b * b;\n"
"    float s2 = min(max(var_ub, 0.0f), b2);\n"
"    if (s2 <= 1e-18f) return 0.0f;\n"
"    float denom = max(b2 + s2, 1e-24f);\n"
"    float t1 = log(max(b2 / denom, 1e-30f)) - (s2 / max(b, 1e-12f));\n"
"    float t2 = log(max(s2 / denom, 1e-30f)) + b;\n"
"    return max(logaddexp_f32(t1, t2), 0.0f);\n"
"}\n"
"\n"
"inline float trunc_normal_cgf_msl(float var_est, float bound_b, float bennett_cap) {\n"
"    float v = max(var_est, 0.0f);\n"
"    float b = max(bound_b, 0.0f);\n"
"    float sigma = sqrt(v);\n"
"    if (sigma <= 1e-6f || b <= 1e-8f) return 0.0f;\n"
"    float z1 = (b - v) / sigma;\n"
"    float z0 = b / sigma;\n"
"    float raw = max(0.5f * v + log_ndtr_msl(z1) - log_ndtr_msl(z0), 0.0f);\n"
"    return min(min(raw, b), bennett_cap);\n"
"}\n"
"\n"
"/* Canonical 32-lane simdgroup row dot product (shared across Dense & Sparse!) */\n"
"#if EPV_W_BF16\n"
"typedef ushort epv_w_t;\n"
"inline float dot_row_simd32(\n"
"    device const ushort* row_bf16,\n"
"    threadgroup const float* sh_h,\n"
"    uint lane,\n"
"    uint D\n"
") {\n"
"    float acc = 0.0f;\n"
"    uint D_u4 = ((D & 7u) == 0u) ? (D >> 3) : 0u;\n"
"    device const uint4* row_u4 = reinterpret_cast<device const uint4*>(row_bf16);\n"
"    for (uint idx = lane; idx < D_u4; idx += 32u) {\n"
"        uint4 pk = row_u4[idx];\n"
"        uint base = idx << 3;\n"
"        acc = fma(bf16_lo_to_f32(pk.x), sh_h[base + 0u], acc);\n"
"        acc = fma(bf16_hi_to_f32(pk.x), sh_h[base + 1u], acc);\n"
"        acc = fma(bf16_lo_to_f32(pk.y), sh_h[base + 2u], acc);\n"
"        acc = fma(bf16_hi_to_f32(pk.y), sh_h[base + 3u], acc);\n"
"        acc = fma(bf16_lo_to_f32(pk.z), sh_h[base + 4u], acc);\n"
"        acc = fma(bf16_hi_to_f32(pk.z), sh_h[base + 5u], acc);\n"
"        acc = fma(bf16_lo_to_f32(pk.w), sh_h[base + 6u], acc);\n"
"        acc = fma(bf16_hi_to_f32(pk.w), sh_h[base + 7u], acc);\n"
"    }\n"
"    for (uint j = (D_u4 << 3) + lane; j < D; j += 32u) {\n"
"        acc = fma(as_type<float>(uint(row_bf16[j]) << 16), sh_h[j], acc);\n"
"    }\n"
"    return simd_sum(acc);\n"
"}\n"
"#else\n"
"typedef float epv_w_t;\n"
"inline float dot_row_simd32(\n"
"    device const float* row_f32,\n"
"    threadgroup const float* sh_h,\n"
"    uint lane,\n"
"    uint D\n"
") {\n"
"    float acc = 0.0f;\n"
"    uint D4 = ((D & 3u) == 0u) ? (D >> 2) : 0u;\n"
"    device const float4* row_f4 = reinterpret_cast<device const float4*>(row_f32);\n"
"    for (uint idx = lane; idx < D4; idx += 32u) {\n"
"        float4 wv = row_f4[idx];\n"
"        uint base = idx << 2;\n"
"        acc = fma(wv.x, sh_h[base + 0u], acc);\n"
"        acc = fma(wv.y, sh_h[base + 1u], acc);\n"
"        acc = fma(wv.z, sh_h[base + 2u], acc);\n"
"        acc = fma(wv.w, sh_h[base + 3u], acc);\n"
"    }\n"
"    for (uint j = (D4 << 2) + lane; j < D; j += 32u) {\n"
"        acc = fma(row_f32[j], sh_h[j], acc);\n"
"    }\n"
"    return simd_sum(acc);\n"
"}\n"
"#endif\n"
"\n"
"/* 30-step parallel register binary search for exact Top-K threshold across C pages */\n"
"inline float find_topk_threshold_256t(\n"
"    thread const float* vals,\n"
"    thread const bool* valid,\n"
"    uint n_per_thread,\n"
"    uint K_target,\n"
"    uint tid,\n"
"    uint lane,\n"
"    uint sg_id,\n"
"    threadgroup float* smem_f,\n"
"    threadgroup uint* smem_u\n"
") {\n"
"    float loc_min = INFINITY;\n"
"    float loc_max = -INFINITY;\n"
"    uint loc_cnt = 0u;\n"
"    for (uint i = 0u; i < n_per_thread; ++i) {\n"
"        if (valid[i]) {\n"
"            loc_min = min(loc_min, vals[i]);\n"
"            loc_max = max(loc_max, vals[i]);\n"
"            loc_cnt += 1u;\n"
"        }\n"
"    }\n"
"    float sg_min = simd_min(loc_min);\n"
"    float sg_max = simd_max(loc_max);\n"
"    uint sg_cnt = simd_sum(loc_cnt);\n"
"    if (lane == 0u) {\n"
"        smem_f[sg_id] = sg_min;\n"
"        smem_f[8u + sg_id] = sg_max;\n"
"        smem_u[sg_id] = sg_cnt;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float gmin = INFINITY;\n"
"        float gmax = -INFINITY;\n"
"        uint tot = 0u;\n"
"        for (uint s = 0u; s < 8u; ++s) {\n"
"            gmin = min(gmin, smem_f[s]);\n"
"            gmax = max(gmax, smem_f[8u + s]);\n"
"            tot += smem_u[s];\n"
"        }\n"
"        smem_f[16u] = gmin;\n"
"        smem_f[17u] = gmax;\n"
"        smem_u[8u] = tot;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint total_valid = smem_u[8u];\n"
"    if (total_valid == 0u) return INFINITY;\n"
"    if (K_target >= total_valid) return smem_f[16u] - 1.0f;\n"
"    float lo = smem_f[16u];\n"
"    float hi = smem_f[17u];\n"
"    for (uint it = 0u; it < 30u; ++it) {\n"
"        float mid = 0.5f * (lo + hi);\n"
"        uint c_ge = 0u;\n"
"        for (uint i = 0u; i < n_per_thread; ++i) {\n"
"            if (valid[i] && vals[i] >= mid) c_ge += 1u;\n"
"        }\n"
"        uint sg_c = simd_sum(c_ge);\n"
"        if (lane == 0u) smem_u[sg_id] = sg_c;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid == 0u) {\n"
"            uint tot_c = 0u;\n"
"            for (uint s = 0u; s < 8u; ++s) tot_c += smem_u[s];\n"
"            smem_u[9u] = tot_c;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (smem_u[9u] >= K_target) lo = mid; else hi = mid;\n"
"    }\n"
"    return lo;\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Kernel 1 (Fused): P_sub^T Projection + Band Norms + Optional h0_tri\n"
" * ============================================================================ */\n"
"kernel void k_prep_query_fused(\n"
"    device const float* h_in        [[buffer(0)]],\n"
"    device const float* P_sub_T     [[buffer(1)]],\n"
"    device float*       h_sub_out   [[buffer(2)]],\n"
"    device float*       h_norms_out [[buffer(3)]],\n"
"    device float*       h0_tri_out  [[buffer(4)]],\n"
"    constant EpvParams& p           [[buffer(5)]],\n"
"    uint2               tg_id       [[threadgroup_position_in_grid]],\n"
"    uint                tid         [[thread_index_in_threadgroup]],\n"
"    uint                lane        [[thread_index_in_simdgroup]],\n"
"    uint                sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    threadgroup float sh_h[EPV_SH_D];\n"
"    threadgroup float sh_hsub[128];\n"
"    threadgroup float smem[16];\n"
"\n"
"    device const float* h_row = h_in + b * p.D;\n"
"    float sq_loc = 0.0f;\n"
"    for (uint j = tid; j < p.D; j += 256u) {\n"
"        float v = h_row[j] * p.inv_T;\n"
"        sh_h[j] = v;\n"
"        sq_loc = fma(v, v, sq_loc);\n"
"    }\n"
"    float sg_sq = simd_sum(sq_loc);\n"
"    if (lane == 0u) smem[sg_id] = sg_sq;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint D4 = ((p.D & 3u) == 0u) ? (p.D >> 2) : 0u;\n"
"    threadgroup const float4* sh_h4 = reinterpret_cast<threadgroup const float4*>(sh_h);\n"
"    for (uint r = sg_id; r < p.r_sub; r += 8u) {\n"
"        device const float* p_row = P_sub_T + r * p.D;\n"
"        device const float4* p4 = reinterpret_cast<device const float4*>(p_row);\n"
"        float acc = 0.0f;\n"
"        for (uint i = lane; i < D4; i += 32u) {\n"
"            float4 hv = sh_h4[i];\n"
"            float4 pv = p4[i];\n"
"            acc = fma(hv.x, pv.x, acc);\n"
"            acc = fma(hv.y, pv.y, acc);\n"
"            acc = fma(hv.z, pv.z, acc);\n"
"            acc = fma(hv.w, pv.w, acc);\n"
"        }\n"
"        for (uint j = (D4 << 2) + lane; j < p.D; j += 32u) {\n"
"            acc = fma(sh_h[j], p_row[j], acc);\n"
"        }\n"
"        float val = simd_sum(acc);\n"
"        if (lane == 0u) {\n"
"            sh_hsub[r] = val;\n"
"            h_sub_out[b * 128u + r] = val;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    if (tid == 0u) {\n"
"        float h_sq = 0.0f;\n"
"        for (uint s = 0u; s < 8u; ++s) h_sq += smem[s];\n"
"        float b0_sq = 0.0f;\n"
"        for (uint r = 0u; r < p.r_cov; ++r) b0_sq = fma(sh_hsub[r], sh_hsub[r], b0_sq);\n"
"        float b1_sq = 0.0f;\n"
"        for (uint r = p.r_cov; r < p.r_sub; ++r) b1_sq = fma(sh_hsub[r], sh_hsub[r], b1_sq);\n"
"        float par_sq = b0_sq + b1_sq;\n"
"        float b2_sq = max(h_sq - par_sq, 0.0f);\n"
"        float h_norm = sqrt(h_sq);\n"
"        float b2_norm = sqrt(b2_sq);\n"
"        device float* hn = h_norms_out + b * 8u;\n"
"        hn[0] = h_norm;\n"
"        hn[1] = sqrt(b0_sq);\n"
"        hn[2] = sqrt(b1_sq);\n"
"        hn[3] = b2_norm;\n"
"        hn[4] = sqrt(par_sq);\n"
"        hn[5] = b2_norm + 1e-5f * h_norm;\n"
"        hn[6] = sqrt(b1_sq + b2_sq);\n"
"        hn[7] = 0.0f;\n"
"    }\n"
"    if (p.n_tri > 0u) {\n"
"        device float* tri = h0_tri_out + b * 2080u;\n"
"        for (uint i = tid; i < p.r_cov; i += 256u) {\n"
"            uint row_base = (i * (2u * p.r_cov - i + 1u)) >> 1;\n"
"            float hi = sh_hsub[i];\n"
"            tri[row_base] = hi * hi;\n"
"            for (uint j = i + 1u; j < p.r_cov; ++j) {\n"
"                tri[row_base + (j - i)] = 2.0f * hi * sh_hsub[j];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Kernel 2a (Fused Top-1 Stage 1): Page Centroids + Coalesced uint2 4-Packed\n"
" *   BF16 Sketch + Per-Token & Per-Page Cauchy-Schwarz Bounds\n"
" * ============================================================================ */\n"
"kernel void k_fused_stage1_top1(\n"
"    device const float*  h_in        [[buffer(0)]],\n"
"    device const float*  h_sub_in    [[buffer(1)]],\n"
"    device const float*  h_norms_in  [[buffer(2)]],\n"
"    device const float*  centroids   [[buffer(3)]],\n"
"    device const float*  page_meta   [[buffer(4)]],\n"
"    device const ushort* Z_pages_T4  [[buffer(5)]],\n"
"    device const float4* tok_bounds  [[buffer(6)]],\n"
"    device const int*    page_to_voc [[buffer(7)]],\n"
"    device float*        tok_ub_out  [[buffer(8)]],\n"
"    device float*        page_stats  [[buffer(9)]],\n"
"    constant EpvParams&  p           [[buffer(10)]],\n"
"    uint                 c           [[threadgroup_position_in_grid]],\n"
"    uint                 s           [[thread_index_in_threadgroup]],\n"
"    uint                 lane        [[thread_index_in_simdgroup]],\n"
"    uint                 sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    if (c >= p.C) return;\n"
"    threadgroup float sh_hsub[8][128];\n"
"    threadgroup float sm_cent[8][4];\n"
"    threadgroup float sh_page_ub[8];\n"
"    threadgroup float sm_val[4];\n"
"    threadgroup uint  sm_idx[4];\n"
"    threadgroup float sm_ub[4];\n"
"\n"
"    device const float* cent_row = centroids + c * p.D;\n"
"    device const float4* c4 = reinterpret_cast<device const float4*>(cent_row);\n"
"    uint D4 = ((p.D & 3u) == 0u) ? (p.D >> 2) : 0u;\n"
"\n"
"    bool valid_slot = (s < p.B_V) && (page_to_voc[c * p.B_V + s] >= 0);\n"
"    float4 tb = (s < p.B_V) ? tok_bounds[c * p.B_V + s] : float4(0.0f);\n"
"    uint r4_cnt = (((p.r_sub * p.B_V) & 3u) == 0u) ? (p.r_sub >> 2) : 0u;\n"
"    device const uint2* z_u2_base = reinterpret_cast<device const uint2*>(Z_pages_T4 + c * p.r_sub * p.B_V);\n"
"    device const ushort* z_rem_base = Z_pages_T4 + c * p.r_sub * p.B_V + (r4_cnt << 2) * p.B_V;\n"
"\n"
"    for (uint b_base = 0u; b_base < p.B; b_base += 8u) {\n"
"        uint nb = min(8u, p.B - b_base);\n"
"        float c_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"        for (uint i = s; i < D4; i += 128u) {\n"
"            float4 cv = c4[i];\n"
"            for (uint u = 0u; u < nb; ++u) {\n"
"                device const float4* h4 = reinterpret_cast<device const float4*>(h_in + (b_base + u) * p.D);\n"
"                float4 hv = h4[i];\n"
"                c_acc[u] = fma(hv.x, cv.x, c_acc[u]);\n"
"                c_acc[u] = fma(hv.y, cv.y, c_acc[u]);\n"
"                c_acc[u] = fma(hv.z, cv.z, c_acc[u]);\n"
"                c_acc[u] = fma(hv.w, cv.w, c_acc[u]);\n"
"            }\n"
"        }\n"
"        for (uint j = (D4 << 2) + s; j < p.D; j += 128u) {\n"
"            float cj = cent_row[j];\n"
"            for (uint u = 0u; u < nb; ++u) {\n"
"                c_acc[u] = fma(h_in[(b_base + u) * p.D + j], cj, c_acc[u]);\n"
"            }\n"
"        }\n"
"        for (uint u = 0u; u < nb; ++u) {\n"
"            float sg_sum = simd_sum(c_acc[u]);\n"
"            if (lane == 0u) sm_cent[u][sg_id] = sg_sum;\n"
"        }\n"
"        if (s < p.r_sub) {\n"
"            for (uint u = 0u; u < nb; ++u) sh_hsub[u][s] = h_sub_in[(b_base + u) * 128u + s];\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        if (s < nb) {\n"
"            uint b = b_base + s;\n"
"            float dot_c = sm_cent[s][0] + sm_cent[s][1] + sm_cent[s][2] + sm_cent[s][3];\n"
"            device const float* pm = page_meta + c * 12u;\n"
"            device const float* hn = h_norms_in + b * 8u;\n"
"            float slack = p.ieee_eps * hn[0] * pm[10] + pm[3];\n"
"            float rad1 = hn[0] * pm[4];\n"
"            float rad2 = hn[1] * pm[5] + hn[6] * pm[6];\n"
"            float rad3 = hn[1] * pm[7] + hn[2] * pm[8] + hn[3] * pm[9];\n"
"            sh_page_ub[s] = (dot_c + pm[2]) + min(min(rad1, rad2), rad3) + slack;\n"
"        }\n"
"\n"
"        float dots[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"        if (valid_slot) {\n"
"            for (uint r4 = 0u; r4 < r4_cnt; ++r4) {\n"
"                uint2 pk = z_u2_base[r4 * p.B_V + s];\n"
"                float z0 = bf16_lo_to_f32(pk.x);\n"
"                float z1 = bf16_hi_to_f32(pk.x);\n"
"                float z2 = bf16_lo_to_f32(pk.y);\n"
"                float z3 = bf16_hi_to_f32(pk.y);\n"
"                uint rb = r4 << 2;\n"
"                for (uint u = 0u; u < nb; ++u) {\n"
"                    dots[u] = fma(sh_hsub[u][rb + 0u], z0, dots[u]);\n"
"                    dots[u] = fma(sh_hsub[u][rb + 1u], z1, dots[u]);\n"
"                    dots[u] = fma(sh_hsub[u][rb + 2u], z2, dots[u]);\n"
"                    dots[u] = fma(sh_hsub[u][rb + 3u], z3, dots[u]);\n"
"                }\n"
"            }\n"
"            for (uint rr = (r4_cnt << 2); rr < p.r_sub; ++rr) {\n"
"                float zv = as_type<float>(uint(z_rem_base[(rr - (r4_cnt << 2)) * p.B_V + s]) << 16);\n"
"                for (uint u = 0u; u < nb; ++u) dots[u] = fma(sh_hsub[u][rr], zv, dots[u]);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        for (uint u = 0u; u < nb; ++u) {\n"
"            uint b = b_base + u;\n"
"            device const float* hn = h_norms_in + b * 8u;\n"
"            float sk = valid_slot ? (dots[u] + tb.w) : -INFINITY;\n"
"            float beta = hn[4] * tb.x + hn[5] * tb.y + p.ieee_eps * hn[0] * tb.z;\n"
"            float u_tok = valid_slot ? (sk + beta) : -INFINITY;\n"
"            if (s < p.B_V) tok_ub_out[(b * p.C + c) * 128u + s] = u_tok;\n"
"\n"
"            float sg_sk = simd_max(sk);\n"
"            uint  sg_bs = simd_min((sk == sg_sk && valid_slot) ? s : 0xFFFFu);\n"
"            float sg_u  = simd_max(u_tok);\n"
"            if (lane == 0u) {\n"
"                sm_val[sg_id] = sg_sk;\n"
"                sm_idx[sg_id] = sg_bs;\n"
"                sm_ub[sg_id]  = sg_u;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (s == 0u) {\n"
"                float p_sk = -INFINITY;\n"
"                uint  p_bs = 0u;\n"
"                float p_ut = -INFINITY;\n"
"                for (uint w = 0u; w < 4u; ++w) {\n"
"                    if (sm_val[w] > p_sk) { p_sk = sm_val[w]; p_bs = sm_idx[w]; }\n"
"                    p_ut = max(p_ut, sm_ub[w]);\n"
"                }\n"
"                device float* ps = page_stats + (b * p.C + c) * 8u;\n"
"                ps[0] = min(sh_page_ub[u], p_ut);\n"
"                ps[1] = p_sk;\n"
"                ps[2] = float(p_bs);\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Kernel 2b: Full Page Moments (Centroids + Packed Exact r_cov Covariance)\n"
" * ============================================================================ */\n"
"kernel void k_page_moments_full(\n"
"    device const float*  h_in        [[buffer(0)]],\n"
"    device const float*  h_norms_in  [[buffer(1)]],\n"
"    device const float*  h0_tri_in   [[buffer(2)]],\n"
"    device const float*  centroids   [[buffer(3)]],\n"
"    device const float*  page_meta   [[buffer(4)]],\n"
"    device const float2* band_vmean  [[buffer(5)]],\n"
"    device const float*  cov_packed  [[buffer(6)]],\n"
"    device float4*       mean_rad    [[buffer(7)]],\n"
"    constant EpvParams&  p           [[buffer(8)]],\n"
"    uint                 tg_x        [[threadgroup_position_in_grid]],\n"
"    uint                 lane        [[thread_index_in_simdgroup]],\n"
"    uint                 sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint c = tg_x * 8u + sg_id;\n"
"    if (c >= p.C) return;\n"
"    device const float* cent_row = centroids + c * p.D;\n"
"    device const float* cov_row = cov_packed + c * p.n_tri;\n"
"    float acc_m[8];\n"
"    float acc_v[8];\n"
"    uint D4 = ((p.D & 3u) == 0u) ? (p.D >> 2) : 0u;\n"
"    device const float4* c4 = reinterpret_cast<device const float4*>(cent_row);\n"
"    for (uint b_base = 0u; b_base < p.B; b_base += 8u) {\n"
"        uint nb = min(8u, p.B - b_base);\n"
"        for (uint u = 0u; u < nb; ++u) { acc_m[u] = 0.0f; acc_v[u] = 0.0f; }\n"
"        for (uint i = lane; i < D4; i += 32u) {\n"
"            float4 cv = c4[i];\n"
"            for (uint u = 0u; u < nb; ++u) {\n"
"                device const float4* h4 = reinterpret_cast<device const float4*>(h_in + (b_base + u) * p.D);\n"
"                float4 hv = h4[i] * p.inv_T;\n"
"                acc_m[u] = fma(hv.x, cv.x, acc_m[u]);\n"
"                acc_m[u] = fma(hv.y, cv.y, acc_m[u]);\n"
"                acc_m[u] = fma(hv.z, cv.z, acc_m[u]);\n"
"                acc_m[u] = fma(hv.w, cv.w, acc_m[u]);\n"
"            }\n"
"        }\n"
"        for (uint j = (D4 << 2) + lane; j < p.D; j += 32u) {\n"
"            float cj = cent_row[j];\n"
"            for (uint u = 0u; u < nb; ++u) {\n"
"                acc_m[u] = fma(h_in[(b_base + u) * p.D + j] * p.inv_T, cj, acc_m[u]);\n"
"            }\n"
"        }\n"
"        for (uint t = lane; t < p.n_tri; t += 32u) {\n"
"            float cv_t = cov_row[t];\n"
"            for (uint u = 0u; u < nb; ++u) {\n"
"                acc_v[u] = fma(h0_tri_in[(b_base + u) * 2080u + t], cv_t, acc_v[u]);\n"
"            }\n"
"        }\n"
"        for (uint u = 0u; u < nb; ++u) {\n"
"            float dot_val = simd_sum(acc_m[u]);\n"
"            float var_par = max(simd_sum(acc_v[u]), 0.0f);\n"
"            if (lane == 0u) {\n"
"                uint b = b_base + u;\n"
"                device const float* pm = page_meta + c * 12u;\n"
"                device const float* hn = h_norms_in + b * 8u;\n"
"                float2 bv = band_vmean[c];\n"
"                float bias_mean = pm[2] * p.inv_T;\n"
"                float bias_dev = pm[3] * fabs(p.inv_T);\n"
"                float slack = p.ieee_eps * hn[0] * pm[10] + bias_dev;\n"
"                float rad1 = hn[0] * pm[4];\n"
"                float rad2 = hn[1] * pm[5] + hn[6] * pm[6];\n"
"                float rad3 = hn[1] * pm[7] + hn[2] * pm[8] + hn[3] * pm[9];\n"
"                float rad = min(min(rad1, rad2), rad3) + slack;\n"
"                float var_m = var_par + hn[2] * hn[2] * bv.x + hn[3] * hn[3] * bv.y;\n"
"                float sig_ub = sqrt(var_par) + hn[6] * pm[11] + slack;\n"
"                mean_rad[b * p.C + c] = float4(dot_val + bias_mean, rad, var_m, sig_ub * sig_ub);\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Kernel 3: Coalesced (C, r_sub, B_V) BF16 Subspace Sketch + Page Bounds\n"
" * ============================================================================ */\n"
"kernel void k_sketch_and_page_bounds(\n"
"    device const float*  h_sub_in     [[buffer(0)]],\n"
"    device const float*  h_norms_in   [[buffer(1)]],\n"
"    device const ushort* Z_pages_T    [[buffer(2)]],\n"
"    device const float4* tok_bounds   [[buffer(3)]],\n"
"    device const int*    page_to_voc  [[buffer(4)]],\n"
"    device const float*  page_meta    [[buffer(5)]],\n"
"    device const float4* mean_rad     [[buffer(6)]],\n"
"    device float*        tok_ub_out   [[buffer(7)]],\n"
"    device float*        tok_lb_out   [[buffer(8)]],\n"
"    device float*        page_stats   [[buffer(9)]],\n"
"    device float*        page_lub_sk  [[buffer(10)]],\n"
"    constant EpvParams&  p            [[buffer(11)]],\n"
"    constant uint&       need_im_cgf  [[buffer(12)]],\n"
"    uint                 c            [[threadgroup_position_in_grid]],\n"
"    uint                 s            [[thread_index_in_threadgroup]],\n"
"    uint                 lane         [[thread_index_in_simdgroup]],\n"
"    uint                 sg_id        [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    if (c >= p.C) return;\n"
"    threadgroup float sh_hsub[8][128];\n"
"    threadgroup float sm_val[4];\n"
"    threadgroup uint  sm_idx[4];\n"
"    threadgroup float sm_ub[4];\n"
"    threadgroup float sm_lb[4];\n"
"    threadgroup float sm_eu[4];\n"
"    threadgroup float sm_el[4];\n"
"\n"
"    bool valid_slot = (s < p.B_V) && (page_to_voc[c * p.B_V + s] >= 0);\n"
"    float4 tb = (s < p.B_V) ? tok_bounds[c * p.B_V + s] : float4(0.0f);\n"
"    device const ushort* z_base = Z_pages_T + c * p.r_sub * p.B_V;\n"
"    uint r4_cnt = (((p.r_sub * p.B_V) & 3u) == 0u) ? (p.r_sub >> 2) : 0u;\n"
"    float log_mc = page_meta[c * 12u + 1u];\n"
"    float max_wnorm = page_meta[c * 12u + 10u];\n"
"\n"
"    for (uint b_base = 0u; b_base < p.B; b_base += 8u) {\n"
"        uint nb = min(8u, p.B - b_base);\n"
"        if (s < p.r_sub) {\n"
"            for (uint u = 0u; u < nb; ++u) {\n"
"                sh_hsub[u][s] = h_sub_in[(b_base + u) * 128u + s];\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        float dots[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"        if (valid_slot) {\n"
"            device const uint2* z_u2 = reinterpret_cast<device const uint2*>(z_base);\n"
"            for (uint r4 = 0u; r4 < r4_cnt; ++r4) {\n"
"                uint2 pk = z_u2[r4 * p.B_V + s];\n"
"                float z0 = bf16_lo_to_f32(pk.x);\n"
"                float z1 = bf16_hi_to_f32(pk.x);\n"
"                float z2 = bf16_lo_to_f32(pk.y);\n"
"                float z3 = bf16_hi_to_f32(pk.y);\n"
"                uint rb = r4 << 2;\n"
"                for (uint u = 0u; u < nb; ++u) {\n"
"                    dots[u] = fma(sh_hsub[u][rb + 0u], z0, dots[u]);\n"
"                    dots[u] = fma(sh_hsub[u][rb + 1u], z1, dots[u]);\n"
"                    dots[u] = fma(sh_hsub[u][rb + 2u], z2, dots[u]);\n"
"                    dots[u] = fma(sh_hsub[u][rb + 3u], z3, dots[u]);\n"
"                }\n"
"            }\n"
"            device const ushort* z_rem = z_base + (r4_cnt << 2) * p.B_V;\n"
"            for (uint rr = (r4_cnt << 2); rr < p.r_sub; ++rr) {\n"
"                float zv = as_type<float>(uint(z_rem[(rr - (r4_cnt << 2)) * p.B_V + s]) << 16);\n"
"                for (uint u = 0u; u < nb; ++u) {\n"
"                    dots[u] = fma(sh_hsub[u][rr], zv, dots[u]);\n"
"                }\n"
"            }\n"
"        }\n"
"\n"
"        for (uint u = 0u; u < nb; ++u) {\n"
"            uint b = b_base + u;\n"
"            device const float* hn = h_norms_in + b * 8u;\n"
"            float sk = valid_slot ? (dots[u] + tb.w * p.inv_T) : -INFINITY;\n"
"            float beta = hn[4] * tb.x + hn[5] * tb.y + p.ieee_eps * hn[0] * tb.z;\n"
"            float u_tok = valid_slot ? (sk + beta) : -INFINITY;\n"
"            float l_tok = valid_slot ? (sk - beta) : -INFINITY;\n"
"            if (s < p.B_V) {\n"
"                tok_ub_out[(b * p.C + c) * 128u + s] = u_tok;\n"
"                if (need_im_cgf != 0u) {\n"
"                    tok_lb_out[(b * p.C + c) * 128u + s] = l_tok;\n"
"                }\n"
"            }\n"
"\n"
"            float sg_sk = simd_max(sk);\n"
"            uint cand_s = (sk == sg_sk && valid_slot) ? s : 0xFFFFu;\n"
"            uint sg_best_s = simd_min(cand_s);\n"
"            float sg_u = simd_max(u_tok);\n"
"            if (lane == 0u) {\n"
"                sm_val[sg_id] = sg_sk;\n"
"                sm_idx[sg_id] = sg_best_s;\n"
"                sm_ub[sg_id] = sg_u;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"            float page_max_sk = -INFINITY;\n"
"            uint  page_best_s = 0u;\n"
"            float page_max_utok = -INFINITY;\n"
"            if (s == 0u) {\n"
"                for (uint w = 0u; w < 4u; ++w) {\n"
"                    if (sm_val[w] > page_max_sk) {\n"
"                        page_max_sk = sm_val[w];\n"
"                        page_best_s = sm_idx[w];\n"
"                    }\n"
"                    page_max_utok = max(page_max_utok, sm_ub[w]);\n"
"                }\n"
"                if (need_im_cgf != 0u) {\n"
"                    sm_val[0] = page_max_sk;\n"
"                    sm_idx[0] = page_best_s;\n"
"                    sm_ub[0]  = page_max_utok;\n"
"                } else {\n"
"                    float4 mr = mean_rad[b * p.C + c];\n"
"                    float pub = min(mr.x + mr.y, page_max_utok);\n"
"                    device float* ps = page_stats + (b * p.C + c) * 8u;\n"
"                    ps[0] = pub;\n"
"                    ps[1] = page_max_sk;\n"
"                    ps[2] = float(page_best_s);\n"
"                }\n"
"            }\n"
"\n"
"            if (need_im_cgf != 0u) {\n"
"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"                page_max_utok = sm_ub[0];\n"
"                float exp_u = (u_tok > -1e30f) ? exp(u_tok - page_max_utok) : 0.0f;\n"
"                float sg_eu = simd_sum(exp_u);\n"
"                float sg_lmax = simd_max(l_tok);\n"
"                if (lane == 0u) {\n"
"                    sm_eu[sg_id] = sg_eu;\n"
"                    sm_lb[sg_id] = sg_lmax;\n"
"                }\n"
"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"                float page_max_ltok = max(max(sm_lb[0], sm_lb[1]), max(sm_lb[2], sm_lb[3]));\n"
"                float exp_l = (l_tok > -1e30f && page_max_ltok > -1e30f) ? exp(l_tok - page_max_ltok) : 0.0f;\n"
"                float sg_el = simd_sum(exp_l);\n"
"                if (lane == 0u) sm_el[sg_id] = sg_el;\n"
"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"                if (s == 0u) {\n"
"                    float lse_u_tok = (page_max_utok > -1e30f)\n"
"                        ? (page_max_utok + log(max(sm_eu[0] + sm_eu[1] + sm_eu[2] + sm_eu[3], 1e-38f)))\n"
"                        : -INFINITY;\n"
"                    float lse_l_tok = (page_max_ltok > -1e30f)\n"
"                        ? (page_max_ltok + log(max(sm_el[0] + sm_el[1] + sm_el[2] + sm_el[3], 1e-38f)))\n"
"                        : -INFINITY;\n"
"                    float4 mr = mean_rad[b * p.C + c];\n"
"                    float mean_lg = mr.x;\n"
"                    float band_rad = mr.y;\n"
"                    float var_m = mr.z;\n"
"                    float var_ub = mr.w;\n"
"                    float dub_base = bennett_cgf_msl(var_ub, band_rad);\n"
"                    float dm = trunc_normal_cgf_msl(var_m, band_rad, dub_base);\n"
"                    float lb_jit = p.ieee_eps * hn[0] * max_wnorm;\n"
"                    float li_base = log_mc + mean_lg - lb_jit;\n"
"                    float lm_val  = log_mc + mean_lg + dm;\n"
"                    float lub_base = log_mc + mean_lg + dub_base;\n"
"                    float b_sk = max(page_max_utok - mean_lg, 0.0f);\n"
"                    float dub_sk = bennett_cgf_msl(var_ub, min(band_rad, b_sk));\n"
"                    float lub_sk = min(log_mc + mean_lg + dub_sk, lse_u_tok);\n"
"                    float li_sk  = max(li_base, lse_l_tok);\n"
"\n"
"                    device float* ps = page_stats + (b * p.C + c) * 8u;\n"
"                    ps[0] = min(mean_lg + band_rad, page_max_utok);\n"
"                    ps[1] = sm_val[0];\n"
"                    ps[2] = float(sm_idx[0]);\n"
"                    ps[3] = max(lm_val, sm_val[0]);\n"
"                    ps[4] = li_base;\n"
"                    ps[5] = lm_val;\n"
"                    ps[6] = lub_base;\n"
"                    ps[7] = li_sk;\n"
"                    page_lub_sk[b * p.C + c] = lub_sk;\n"
"                }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Kernel 4a: Exact 8-Token Seed Evaluation + Surviving-Page Compaction (Top-1)\n"
" * ============================================================================ */\n"
"kernel void k_seed_and_compact_top1(\n"
"    device const float*   h_in        [[buffer(0)]],\n"
"    device const epv_w_t* W_pages     [[buffer(1)]],\n"
"    device const float4*  tok_bounds  [[buffer(2)]],\n"
"    device const int*     page_to_voc [[buffer(3)]],\n"
"    device const float*   page_stats  [[buffer(4)]],\n"
"    device uint*          sel_pages   [[buffer(5)]],\n"
"    device uint*          sel_counts  [[buffer(6)]],\n"
"    device float*         sel_floats  [[buffer(7)]],\n"
"    constant EpvParams&   p           [[buffer(8)]],\n"
"    uint2                 tg_id       [[threadgroup_position_in_grid]],\n"
"    uint                  tid         [[thread_index_in_threadgroup]],\n"
"    uint                  lane        [[thread_index_in_simdgroup]],\n"
"    uint                  sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    threadgroup float sh_h[EPV_SH_D];\n"
"    threadgroup float sm_v[8];\n"
"    threadgroup uint  sm_c[8];\n"
"    threadgroup uint  seed_c[8];\n"
"    threadgroup uint  seed_s[8];\n"
"    threadgroup atomic_uint surv_cnt;\n"
"\n"
"    for (uint j = tid; j < p.D; j += 256u) {\n"
"        sh_h[j] = h_in[b * p.D + j] * p.inv_T;\n"
"    }\n"
"    if (tid == 0u) atomic_store_explicit(&surv_cnt, 0u, memory_order_relaxed);\n"
"\n"
"    float reg_sk[EPV_PPT];\n"
"    float reg_pub[EPV_PPT];\n"
"    uint  reg_c[EPV_PPT];\n"
"    for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"        uint c = tid + i * 256u;\n"
"        reg_c[i] = c;\n"
"        if (c < p.C) {\n"
"            device const float* ps = page_stats + (b * p.C + c) * 8u;\n"
"            reg_pub[i] = ps[0];\n"
"            reg_sk[i]  = ps[1];\n"
"        } else {\n"
"            reg_pub[i] = -INFINITY;\n"
"            reg_sk[i]  = -INFINITY;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint n_seeds = min(8u, p.C);\n"
"    for (uint k = 0u; k < n_seeds; ++k) {\n"
"        float loc_best = -INFINITY;\n"
"        uint  loc_c = 0xFFFFu;\n"
"        for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"            if (reg_sk[i] > loc_best) {\n"
"                loc_best = reg_sk[i];\n"
"                loc_c = reg_c[i];\n"
"            }\n"
"        }\n"
"        float sg_best = simd_max(loc_best);\n"
"        uint  sg_c = simd_min((loc_best == sg_best) ? loc_c : 0xFFFFu);\n"
"        if (lane == 0u) { sm_v[sg_id] = sg_best; sm_c[sg_id] = sg_c; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid == 0u) {\n"
"            float gb = -INFINITY;\n"
"            uint  gc = 0u;\n"
"            for (uint w = 0u; w < 8u; ++w) {\n"
"                if (sm_v[w] > gb || (sm_v[w] == gb && sm_c[w] < gc)) {\n"
"                    gb = sm_v[w];\n"
"                    gc = sm_c[w];\n"
"                }\n"
"            }\n"
"            seed_c[k] = gc;\n"
"            seed_s[k] = uint(page_stats[(b * p.C + gc) * 8u + 2u]);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        uint picked_c = seed_c[k];\n"
"        for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"            if (reg_c[i] == picked_c) reg_sk[i] = -INFINITY;\n"
"        }\n"
"    }\n"
"\n"
"    float seed_lg = -INFINITY;\n"
"    int   seed_vid = 0x7fffffff;\n"
"    if (sg_id < n_seeds) {\n"
"        uint sc = seed_c[sg_id];\n"
"        uint ss = seed_s[sg_id];\n"
"        uint flat_slot = sc * p.B_V + ss;\n"
"        int vid = page_to_voc[flat_slot];\n"
"        if (vid >= 0) {\n"
"            float dot = dot_row_simd32(W_pages + ulong(flat_slot) * ulong(p.D), sh_h, lane, p.D);\n"
"            seed_lg = dot + tok_bounds[flat_slot].w * p.inv_T;\n"
"            seed_vid = vid;\n"
"        }\n"
"    }\n"
"    if (lane == 0u) {\n"
"        sm_v[sg_id] = seed_lg;\n"
"        sm_c[sg_id] = uint(seed_vid);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float best_l = -INFINITY;\n"
"        uint  best_id = 0x7fffffffu;\n"
"        for (uint w = 0u; w < n_seeds; ++w) {\n"
"            if (sm_v[w] > best_l || (sm_v[w] == best_l && sm_c[w] < best_id)) {\n"
"                best_l = sm_v[w];\n"
"                best_id = sm_c[w];\n"
"            }\n"
"        }\n"
"        sm_v[0] = best_l;\n"
"        sm_c[0] = best_id;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float thresh = sm_v[0] - p.tie_eps;\n"
"\n"
"    for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"        if (reg_c[i] < p.C && reg_pub[i] >= thresh) {\n"
"            uint pos = atomic_fetch_add_explicit(&surv_cnt, 1u, memory_order_relaxed);\n"
"            sel_pages[b * p.C + pos] = reg_c[i];\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        sel_counts[b * 8u + 0u] = atomic_load_explicit(&surv_cnt, memory_order_relaxed);\n"
"        sel_counts[b * 8u + 1u] = sm_c[0];\n"
"        sel_counts[b * 8u + 2u] = n_seeds;\n"
"        sel_floats[b * 8u + 0u] = sm_v[0];\n"
"    }\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Kernel 5a: Grid-Stride Sparse Gather-GEMV + Per-Token Pruning (Top-1)\n"
" * ============================================================================ */\n"
"kernel void k_sparse_verify_top1(\n"
"    device const float*   h_in        [[buffer(0)]],\n"
"    device const epv_w_t* W_pages     [[buffer(1)]],\n"
"    device const float4*  tok_bounds  [[buffer(2)]],\n"
"    device const int*     page_to_voc [[buffer(3)]],\n"
"    device const float*   tok_ub_in   [[buffer(4)]],\n"
"    device const uint*    sel_pages   [[buffer(5)]],\n"
"    device const uint*    sel_counts  [[buffer(6)]],\n"
"    device const float*   sel_floats  [[buffer(7)]],\n"
"    device float4*        partials    [[buffer(8)]],\n"
"    device int*           part_vids   [[buffer(9)]],\n"
"    constant EpvParams&   p           [[buffer(10)]],\n"
"    uint2                 tg_id       [[threadgroup_position_in_grid]],\n"
"    uint                  tid         [[thread_index_in_threadgroup]],\n"
"    uint                  lane        [[thread_index_in_simdgroup]],\n"
"    uint                  sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint tg_x = tg_id.x;\n"
"    uint b    = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    uint n_surv = sel_counts[b * 8u + 0u];\n"
"    uint out_slot = b * 128u + tg_x;\n"
"    if (tg_x >= n_surv) {\n"
"        if (tid == 0u) {\n"
"            partials[out_slot] = float4(-INFINITY, 0.0f, 0.0f, 0.0f);\n"
"            part_vids[out_slot] = 0x7fffffff;\n"
"        }\n"
"        return;\n"
"    }\n"
"\n"
"    threadgroup float sh_h[EPV_SH_D];\n"
"    threadgroup float sm_l[8];\n"
"    threadgroup int   sm_id[8];\n"
"    threadgroup uint  sm_r[8];\n"
"\n"
"    for (uint j = tid; j < p.D; j += 256u) {\n"
"        sh_h[j] = h_in[b * p.D + j] * p.inv_T;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    float seed_lmax = sel_floats[b * 8u + 0u];\n"
"    float thresh = seed_lmax - p.tie_eps;\n"
"    float best_l = -INFINITY;\n"
"    int   best_id = 0x7fffffff;\n"
"    uint  rows_eval = 0u;\n"
"\n"
"    for (uint p_i = tg_x; p_i < n_surv; p_i += 96u) {\n"
"        uint c = sel_pages[b * p.C + p_i];\n"
"        for (uint s = sg_id; s < p.B_V; s += 8u) {\n"
"            float u_tok = tok_ub_in[(b * p.C + c) * 128u + s];\n"
"            if (u_tok < thresh) continue;\n"
"            uint flat_slot = c * p.B_V + s;\n"
"            int vid = page_to_voc[flat_slot];\n"
"            if (vid < 0) continue;\n"
"            float dot = dot_row_simd32(W_pages + ulong(flat_slot) * ulong(p.D), sh_h, lane, p.D);\n"
"            float lg = dot + tok_bounds[flat_slot].w * p.inv_T;\n"
"            if (lane == 0u) {\n"
"                rows_eval += 1u;\n"
"                if (lg > best_l || (lg == best_l && vid < best_id)) {\n"
"                    best_l = lg;\n"
"                    best_id = vid;\n"
"                    thresh = max(thresh, best_l - p.tie_eps);\n"
"                }\n"
"            }\n"
"            thresh = simd_broadcast_first(thresh);\n"
"        }\n"
"    }\n"
"\n"
"    if (lane == 0u) {\n"
"        sm_l[sg_id] = best_l;\n"
"        sm_id[sg_id] = best_id;\n"
"        sm_r[sg_id] = rows_eval;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float gl = -INFINITY;\n"
"        int   gid = 0x7fffffff;\n"
"        uint  gr = 0u;\n"
"        for (uint w = 0u; w < 8u; ++w) {\n"
"            gr += sm_r[w];\n"
"            if (sm_l[w] > gl || (sm_l[w] == gl && sm_id[w] < gid)) {\n"
"                gl = sm_l[w];\n"
"                gid = sm_id[w];\n"
"            }\n"
"        }\n"
"        partials[out_slot] = float4(gl, float(gr), 0.0f, 0.0f);\n"
"        part_vids[out_slot] = gid;\n"
"    }\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Kernel 6a: Final Top-1 Reduction (1 TG per batch item, 128 threads)\n"
" * ============================================================================ */\n"
"kernel void k_reduce_top1_final(\n"
"    device const uint*   sel_counts  [[buffer(0)]],\n"
"    device const float*  sel_floats  [[buffer(1)]],\n"
"    device const float4* partials    [[buffer(2)]],\n"
"    device const int*    part_vids   [[buffer(3)]],\n"
"    device int*          out_ints    [[buffer(4)]],\n"
"    device float*        out_floats  [[buffer(5)]],\n"
"    constant EpvParams&  p           [[buffer(6)]],\n"
"    uint2                tg_id       [[threadgroup_position_in_grid]],\n"
"    uint                 tid         [[thread_index_in_threadgroup]],\n"
"    uint                 lane        [[thread_index_in_simdgroup]],\n"
"    uint                 sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    threadgroup float sm_l[4];\n"
"    threadgroup int   sm_id[4];\n"
"    threadgroup float sm_r[4];\n"
"\n"
"    float lg = -INFINITY;\n"
"    int   vid = 0x7fffffff;\n"
"    float rr = 0.0f;\n"
"    if (tid < 96u) {\n"
"        float4 pt = partials[b * 128u + tid];\n"
"        lg = pt.x;\n"
"        rr = pt.y;\n"
"        vid = part_vids[b * 128u + tid];\n"
"    } else if (tid == 96u) {\n"
"        lg = sel_floats[b * 8u + 0u];\n"
"        vid = int(sel_counts[b * 8u + 1u]);\n"
"        rr = float(sel_counts[b * 8u + 2u]);\n"
"    }\n"
"    float sg_l = simd_max(lg);\n"
"    int   sg_id_min = simd_min((lg == sg_l) ? vid : 0x7fffffff);\n"
"    float sg_r = simd_sum(rr);\n"
"    if (lane == 0u) {\n"
"        sm_l[sg_id] = sg_l;\n"
"        sm_id[sg_id] = sg_id_min;\n"
"        sm_r[sg_id] = sg_r;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float best_l = -INFINITY;\n"
"        int   best_v = 0x7fffffff;\n"
"        float tot_r  = 0.0f;\n"
"        for (uint w = 0u; w < 4u; ++w) {\n"
"            tot_r += sm_r[w];\n"
"            if (sm_l[w] > best_l || (sm_l[w] == best_l && sm_id[w] < best_v)) {\n"
"                best_l = sm_l[w];\n"
"                best_v = sm_id[w];\n"
"            }\n"
"        }\n"
"        out_ints[b * 4u + 0u] = best_v;\n"
"        out_floats[b * 8u + 0u] = best_l;\n"
"        out_floats[b * 8u + 1u] = min(tot_r, float(p.V));\n"
"    }\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Partition & Speculative Wave Kernels (Single-Command-Buffer I/M-Sandwich)\n"
" * ============================================================================ */\n"
"\n"
"kernel void k_select_initial_pages_im(\n"
"    device const float*   h_in         [[buffer(0)]],\n"
"    device const epv_w_t* W_pages      [[buffer(1)]],\n"
"    device const float4*  tok_bounds   [[buffer(2)]],\n"
"    device const int*     vocab_flat   [[buffer(3)]],\n"
"    device const float*   page_stats   [[buffer(4)]],\n"
"    device const int*     draft_ids    [[buffer(5)]],\n"
"    device uchar*         active_mask  [[buffer(6)]],\n"
"    device uint*          sel_pages    [[buffer(7)]],\n"
"    device uint*          sel_counts   [[buffer(8)]],\n"
"    device float*         sel_floats   [[buffer(9)]],\n"
"    constant EpvParams&   p            [[buffer(10)]],\n"
"    constant uint&        is_spec      [[buffer(11)]],\n"
"    uint2                 tg_id        [[threadgroup_position_in_grid]],\n"
"    uint                  tid          [[thread_index_in_threadgroup]],\n"
"    uint                  lane         [[thread_index_in_simdgroup]],\n"
"    uint                  sg_id        [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    threadgroup float sh_h[EPV_SH_D];\n"
"    threadgroup float sm_f[24];\n"
"    threadgroup uint  sm_u[16];\n"
"    threadgroup atomic_uint cnt_eq;\n"
"    threadgroup atomic_uint cnt_gt;\n"
"    threadgroup atomic_uint out_pos;\n"
"\n"
"    float l_draft = 0.0f;\n"
"    uint d_page = 0u;\n"
"    uint d_slot = 0u;\n"
"    if (is_spec != 0u) {\n"
"        for (uint j = tid; j < p.D; j += 256u) sh_h[j] = h_in[b * p.D + j] * p.inv_T;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        int did = draft_ids[b];\n"
"        uint flat_d = uint(vocab_flat[did]);\n"
"        d_page = flat_d / p.B_V;\n"
"        d_slot = flat_d % p.B_V;\n"
"        if (sg_id == 0u) {\n"
"            float dot = dot_row_simd32(W_pages + ulong(flat_d) * ulong(p.D), sh_h, lane, p.D);\n"
"            if (lane == 0u) sm_f[20u] = dot + tok_bounds[flat_d].w * p.inv_T;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        l_draft = sm_f[20u];\n"
"    }\n"
"\n"
"    float vals[EPV_PPT];\n"
"    bool  vld[EPV_PPT];\n"
"    uint  cids[EPV_PPT];\n"
"    for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"        uint c = tid + i * 256u;\n"
"        cids[i] = c;\n"
"        if (c < p.C) {\n"
"            active_mask[b * p.C + c] = 0u;\n"
"            vals[i] = page_stats[(b * p.C + c) * 8u + 3u];\n"
"            vld[i] = true;\n"
"        } else {\n"
"            vals[i] = -INFINITY;\n"
"            vld[i] = false;\n"
"        }\n"
"    }\n"
"\n"
"    uint K0 = min(max(1u, p.top_k_pages), p.C);\n"
"    float tau = find_topk_threshold_256t(vals, vld, EPV_PPT, K0, tid, lane, sg_id, sm_f, sm_u);\n"
"    if (tid == 0u) {\n"
"        atomic_store_explicit(&cnt_gt, 0u, memory_order_relaxed);\n"
"        atomic_store_explicit(&cnt_eq, 0u, memory_order_relaxed);\n"
"        atomic_store_explicit(&out_pos, 0u, memory_order_relaxed);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"        if (vld[i] && vals[i] > tau) {\n"
"            uint gt_idx = atomic_fetch_add_explicit(&cnt_gt, 1u, memory_order_relaxed);\n"
"            if (gt_idx < K0) {\n"
"                uint pos = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);\n"
"                sel_pages[b * p.C + pos] = cids[i];\n"
"                active_mask[b * p.C + cids[i]] = 1u;\n"
"            }\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint have_gt = atomic_load_explicit(&cnt_gt, memory_order_relaxed);\n"
"    if (have_gt < K0) {\n"
"        uint need_ties = K0 - have_gt;\n"
"        for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"            if (vld[i] && vals[i] == tau) {\n"
"                uint eq_idx = atomic_fetch_add_explicit(&cnt_eq, 1u, memory_order_relaxed);\n"
"                if (eq_idx < need_ties) {\n"
"                    uint pos = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);\n"
"                    sel_pages[b * p.C + pos] = cids[i];\n"
"                    active_mask[b * p.C + cids[i]] = 1u;\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        uint k_opened = min(atomic_load_explicit(&out_pos, memory_order_relaxed), K0);\n"
"        sel_counts[b * 8u + 0u] = k_opened;\n"
"        sel_counts[b * 8u + 2u] = 1u;\n"
"        sel_counts[b * 8u + 3u] = k_opened;\n"
"        sel_counts[b * 8u + 4u] = d_page;\n"
"        sel_counts[b * 8u + 5u] = d_slot;\n"
"        sel_floats[b * 8u + 0u] = -INFINITY;\n"
"        sel_floats[b * 8u + 1u] = l_draft;\n"
"    }\n"
"}\n"
"\n"
"kernel void k_eval_wave_pages_lse(\n"
"    device const float*   h_in        [[buffer(0)]],\n"
"    device const epv_w_t* W_pages     [[buffer(1)]],\n"
"    device const float4*  tok_bounds  [[buffer(2)]],\n"
"    device const int*     page_to_voc [[buffer(3)]],\n"
"    device const uint*    sel_pages   [[buffer(4)]],\n"
"    device const uint*    sel_counts  [[buffer(5)]],\n"
"    device float4*        partials    [[buffer(6)]],\n"
"    constant EpvParams&   p           [[buffer(7)]],\n"
"    uint2                 tg_id       [[threadgroup_position_in_grid]],\n"
"    uint                  tid         [[thread_index_in_threadgroup]],\n"
"    uint                  lane        [[thread_index_in_simdgroup]],\n"
"    uint                  sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint tg_x = tg_id.x;\n"
"    uint b    = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    uint k_wave = sel_counts[b * 8u + 0u];\n"
"    uint out_slot = b * 128u + tg_x;\n"
"    if (tg_x >= k_wave) {\n"
"        if (tid == 0u) partials[out_slot] = float4(-INFINITY, 0.0f, 0.0f, 0.0f);\n"
"        return;\n"
"    }\n"
"\n"
"    threadgroup float sh_h[EPV_SH_D];\n"
"    threadgroup float sm_lse[8];\n"
"    for (uint j = tid; j < p.D; j += 256u) sh_h[j] = h_in[b * p.D + j] * p.inv_T;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    float sg_lse = -INFINITY;\n"
"    for (uint p_i = tg_x; p_i < k_wave; p_i += 96u) {\n"
"        uint c = sel_pages[b * p.C + p_i];\n"
"        for (uint s = sg_id; s < p.B_V; s += 8u) {\n"
"            uint flat_slot = c * p.B_V + s;\n"
"            int vid = page_to_voc[flat_slot];\n"
"            if (vid < 0) continue;\n"
"            float dot = dot_row_simd32(W_pages + ulong(flat_slot) * ulong(p.D), sh_h, lane, p.D);\n"
"            if (lane == 0u) {\n"
"                float lg = dot + tok_bounds[flat_slot].w * p.inv_T;\n"
"                sg_lse = logaddexp_f32(sg_lse, lg);\n"
"            }\n"
"        }\n"
"    }\n"
"    if (lane == 0u) sm_lse[sg_id] = sg_lse;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float tot_lse = -INFINITY;\n"
"        for (uint w = 0u; w < 8u; ++w) tot_lse = logaddexp_f32(tot_lse, sm_lse[w]);\n"
"        partials[out_slot] = float4(tot_lse, 0.0f, 0.0f, 0.0f);\n"
"    }\n"
"}\n"
"\n"
"kernel void k_rebound_and_schedule_wave(\n"
"    device const float*  h_norms_in   [[buffer(0)]],\n"
"    device const float*  page_meta    [[buffer(1)]],\n"
"    device const float4* mean_rad     [[buffer(2)]],\n"
"    device const float*  page_stats   [[buffer(3)]],\n"
"    device const float*  page_lub_sk  [[buffer(4)]],\n"
"    device const float*  tok_ub_in    [[buffer(5)]],\n"
"    device const float4* partials     [[buffer(6)]],\n"
"    device const float*  q_probs_in   [[buffer(7)]],\n"
"    device const float*  u_draws_in   [[buffer(8)]],\n"
"    device uchar*        active_mask  [[buffer(9)]],\n"
"    device uint*         sel_pages    [[buffer(10)]],\n"
"    device uint*         sel_counts   [[buffer(11)]],\n"
"    device float*        sel_floats   [[buffer(12)]],\n"
"    device int*          out_ints     [[buffer(13)]],\n"
"    device float*        out_floats   [[buffer(14)]],\n"
"    constant EpvParams&  p            [[buffer(15)]],\n"
"    constant uint&       is_spec      [[buffer(16)]],\n"
"    constant uint&       wave_idx     [[buffer(17)]],\n"
"    constant uint&       next_step_k  [[buffer(18)]],\n"
"    uint2                tg_id        [[threadgroup_position_in_grid]],\n"
"    uint                 tid          [[thread_index_in_threadgroup]],\n"
"    uint                 lane         [[thread_index_in_simdgroup]],\n"
"    uint                 sg_id        [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    if (wave_idx > 0u && sel_counts[b * 8u + 2u] == 0u) {\n"
"        if (tid == 0u) sel_counts[b * 8u + 0u] = 0u;\n"
"        return;\n"
"    }\n"
"\n"
"    threadgroup float sm_f[32];\n"
"    threadgroup uint  sm_u[16];\n"
"    threadgroup atomic_uint cnt_gt;\n"
"    threadgroup atomic_uint cnt_eq;\n"
"    threadgroup atomic_uint out_pos;\n"
"\n"
"    float w_lse = (tid < 96u) ? partials[b * 128u + tid].x : -INFINITY;\n"
"    float sg_m = simd_max(w_lse);\n"
"    float sg_s = (sg_m > -1e30f) ? simd_sum((w_lse > -1e30f) ? exp(w_lse - sg_m) : 0.0f) : 0.0f;\n"
"    if (lane == 0u) {\n"
"        sm_f[sg_id] = (sg_m > -1e30f) ? (sg_m + log(max(sg_s, 1e-38f))) : -INFINITY;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float cur_lse = sel_floats[b * 8u + 0u];\n"
"        for (uint w = 0u; w < 4u; ++w) cur_lse = logaddexp_f32(cur_lse, sm_f[w]);\n"
"        sel_floats[b * 8u + 0u] = cur_lse;\n"
"        sm_f[24u] = cur_lse;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float lse_pages = sm_f[24u];\n"
"    float l_draft = sel_floats[b * 8u + 1u];\n"
"    uint d_page = sel_counts[b * 8u + 4u];\n"
"    uint d_slot = sel_counts[b * 8u + 5u];\n"
"    bool use_sketch_tight = (p.mode == 3u) && (wave_idx > 0u || next_step_k > 0u);\n"
"\n"
"    if (is_spec != 0u) {\n"
"        bool draft_cold = (active_mask[b * p.C + d_page] == 0u);\n"
"        float sk_dp_nodraft = -INFINITY;\n"
"        if (draft_cold && tid < p.B_V && tid != d_slot) {\n"
"            sk_dp_nodraft = tok_ub_in[(b * p.C + d_page) * 128u + tid];\n"
"        }\n"
"        float sg_dm = simd_max(sk_dp_nodraft);\n"
"        float sg_ds = (sg_dm > -1e30f) ? simd_sum((sk_dp_nodraft > -1e30f) ? exp(sk_dp_nodraft - sg_dm) : 0.0f) : 0.0f;\n"
"        if (lane == 0u) sm_f[sg_id] = (sg_dm > -1e30f) ? (sg_dm + log(max(sg_ds, 1e-38f))) : -INFINITY;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid == 0u) {\n"
"            float lse_dp_sk = -INFINITY;\n"
"            for (uint w = 0u; w < 4u; ++w) lse_dp_sk = logaddexp_f32(lse_dp_sk, sm_f[w]);\n"
"            sm_f[25u] = lse_dp_sk;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"\n"
"    float li_reg[EPV_PPT];\n"
"    float lm_reg[EPV_PPT];\n"
"    float lub_reg[EPV_PPT];\n"
"    float gap_reg[EPV_PPT];\n"
"    bool  cold_reg[EPV_PPT];\n"
"    uint  cid_reg[EPV_PPT];\n"
"    float rows_loc = 0.0f;\n"
"    uint  rem_cold_loc = 0u;\n"
"    float h_norm = h_norms_in[b * 8u + 0u];\n"
"\n"
"    for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"        uint c = tid + i * 256u;\n"
"        cid_reg[i] = c;\n"
"        if (c < p.C) {\n"
"            bool is_act = (active_mask[b * p.C + c] != 0u);\n"
"            if (is_act) {\n"
"                rows_loc += page_meta[c * 12u + 0u];\n"
"                li_reg[i] = -INFINITY;\n"
"                lm_reg[i] = -INFINITY;\n"
"                lub_reg[i] = -INFINITY;\n"
"                gap_reg[i] = -INFINITY;\n"
"                cold_reg[i] = false;\n"
"            } else {\n"
"                rem_cold_loc += 1u;\n"
"                cold_reg[i] = true;\n"
"                device const float* ps = page_stats + (b * p.C + c) * 8u;\n"
"                float li_c  = use_sketch_tight ? ps[7] : ps[4];\n"
"                float lm_c  = ps[5];\n"
"                float lub_c = use_sketch_tight ? page_lub_sk[b * p.C + c] : ps[6];\n"
"                if (is_spec != 0u && c == d_page) {\n"
"                    float m_dp = page_meta[c * 12u + 0u];\n"
"                    if (m_dp > 1.5f) {\n"
"                        float m_rem = m_dp - 1.0f;\n"
"                        float log_mr = log(m_rem);\n"
"                        float4 mr = mean_rad[b * p.C + c];\n"
"                        float diff_l = l_draft - mr.x;\n"
"                        float lb_jit = p.ieee_eps * h_norm * page_meta[c * 12u + 10u];\n"
"                        float diff_lb = max(fabs(diff_l) - lb_jit, 0.0f);\n"
"                        float mu_ex = mr.x - diff_l / m_rem;\n"
"                        float vm_ex = max((m_dp * mr.z - (m_dp / m_rem) * diff_l * diff_l) / m_rem, 0.0f);\n"
"                        float vub_ex = max((m_dp * mr.w - (m_dp / m_rem) * diff_lb * diff_lb) / m_rem, 0.0f);\n"
"                        float rad_ex = mr.y + fabs(diff_l) / m_rem + lb_jit;\n"
"                        float dub_ex = bennett_cgf_msl(vub_ex, rad_ex);\n"
"                        float dm_ex  = trunc_normal_cgf_msl(vm_ex, rad_ex, dub_ex);\n"
"                        li_c  = log_mr + mu_ex - 2.0f * lb_jit;\n"
"                        lm_c  = log_mr + mu_ex + dm_ex;\n"
"                        lub_c = log_mr + mu_ex + dub_ex;\n"
"                        if (use_sketch_tight) lub_c = min(lub_c, sm_f[25u]);\n"
"                    } else {\n"
"                        li_c = -INFINITY; lm_c = -INFINITY; lub_c = -INFINITY;\n"
"                    }\n"
"                }\n"
"                li_reg[i] = li_c;\n"
"                lm_reg[i] = lm_c;\n"
"                lub_reg[i] = lub_c;\n"
"                float sk_u = page_lub_sk[b * p.C + c];\n"
"                float sk_l = ps[7];\n"
"                float d_lu = max(sk_u - sk_l, 0.0f);\n"
"                gap_reg[i] = (d_lu > 1e-12f) ? (sk_u + log(1.0f - exp(-d_lu))) : (sk_u - 30.0f);\n"
"            }\n"
"        } else {\n"
"            li_reg[i] = -INFINITY; lm_reg[i] = -INFINITY; lub_reg[i] = -INFINITY;\n"
"            gap_reg[i] = -INFINITY; cold_reg[i] = false;\n"
"        }\n"
"    }\n"
"\n"
"    float loc_li = -INFINITY; float loc_lm = -INFINITY; float loc_lub = -INFINITY;\n"
"    for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"        loc_li  = logaddexp_f32(loc_li, li_reg[i]);\n"
"        loc_lm  = logaddexp_f32(loc_lm, lm_reg[i]);\n"
"        loc_lub = logaddexp_f32(loc_lub, lub_reg[i]);\n"
"    }\n"
"    float m_li = simd_max(loc_li);\n"
"    float s_li = (m_li > -1e30f) ? simd_sum((loc_li > -1e30f) ? exp(loc_li - m_li) : 0.0f) : 0.0f;\n"
"    float m_lm = simd_max(loc_lm);\n"
"    float s_lm = (m_lm > -1e30f) ? simd_sum((loc_lm > -1e30f) ? exp(loc_lm - m_lm) : 0.0f) : 0.0f;\n"
"    float m_lub = simd_max(loc_lub);\n"
"    float s_lub = (m_lub > -1e30f) ? simd_sum((loc_lub > -1e30f) ? exp(loc_lub - m_lub) : 0.0f) : 0.0f;\n"
"    float sg_rows = simd_sum(rows_loc);\n"
"    uint  sg_rem  = simd_sum(rem_cold_loc);\n"
"    if (lane == 0u) {\n"
"        sm_f[sg_id]       = (m_li > -1e30f)  ? (m_li + log(max(s_li, 1e-38f)))   : -INFINITY;\n"
"        sm_f[8u + sg_id]  = (m_lm > -1e30f)  ? (m_lm + log(max(s_lm, 1e-38f)))   : -INFINITY;\n"
"        sm_f[16u + sg_id] = (m_lub > -1e30f) ? (m_lub + log(max(s_lub, 1e-38f))) : -INFINITY;\n"
"        sm_f[24u + sg_id] = sg_rows;\n"
"        sm_u[sg_id]       = sg_rem;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    if (tid == 0u) {\n"
"        float c_li = -INFINITY; float c_lm = -INFINITY; float c_lub = -INFINITY;\n"
"        float tot_rows = 0.0f;\n"
"        uint  tot_rem  = 0u;\n"
"        for (uint w = 0u; w < 8u; ++w) {\n"
"            c_li  = logaddexp_f32(c_li, sm_f[w]);\n"
"            c_lm  = logaddexp_f32(c_lm, sm_f[8u + w]);\n"
"            c_lub = logaddexp_f32(c_lub, sm_f[16u + w]);\n"
"            tot_rows += sm_f[24u + w];\n"
"            tot_rem  += sm_u[w];\n"
"        }\n"
"        float lse_exact = lse_pages;\n"
"        if (is_spec != 0u && active_mask[b * p.C + d_page] == 0u) {\n"
"            lse_exact = logaddexp_f32(lse_pages, l_draft);\n"
"            tot_rows += 1.0f;\n"
"        }\n"
"        float z_i  = logaddexp_f32(lse_exact, c_li);\n"
"        float z_m  = logaddexp_f32(lse_exact, c_lm);\n"
"        float z_ub = logaddexp_f32(lse_exact, c_lub);\n"
"        if (wave_idx > 0u) {\n"
"            z_i  = max(z_i, out_floats[b * 8u + 3u]);\n"
"            z_ub = min(z_ub, out_floats[b * 8u + 5u]);\n"
"        }\n"
"        uint cur_opened = p.C - tot_rem;\n"
"        bool drill = false;\n"
"\n"
"        if (is_spec != 0u) {\n"
"            float q_p = clamp(q_probs_in[b], 1e-12f, 1.0f);\n"
"            float u_v = u_draws_in[b];\n"
"            float z_prim = (p.mode == 0u) ? lse_exact : ((p.mode == 1u) ? z_i : z_m);\n"
"            float a_lb  = clamp(exp(l_draft - z_ub) / q_p, 0.0f, 1.0f);\n"
"            float a_ub  = clamp(exp(l_draft - z_i)  / q_p, 0.0f, 1.0f);\n"
"            float a_est = clamp(exp(l_draft - z_prim) / q_p, 0.0f, 1.0f);\n"
"            bool acc = (u_v <= a_est);\n"
"            if (p.mode == 3u) {\n"
"                if (u_v <= a_lb) acc = true;\n"
"                if (u_v >  a_ub) acc = false;\n"
"                drill = (u_v > a_lb) && (u_v <= a_ub) && (tot_rem > 0u) && (next_step_k > 0u);\n"
"            }\n"
"            if (wave_idx == 0u) {\n"
"                out_ints[b * 4u + 2u] = (u_v <= a_lb || u_v > a_ub) ? 1 : 0;\n"
"            }\n"
"            out_ints[b * 4u + 1u]   = acc ? 1 : 0;\n"
"            out_floats[b * 8u + 0u] = a_est;\n"
"            out_floats[b * 8u + 1u] = tot_rows;\n"
"            out_floats[b * 8u + 2u] = l_draft;\n"
"            out_floats[b * 8u + 3u] = z_i;\n"
"            out_floats[b * 8u + 4u] = a_lb;\n"
"            out_floats[b * 8u + 5u] = z_ub;\n"
"            out_floats[b * 8u + 6u] = a_ub;\n"
"        } else {\n"
"            float z_prim = (p.mode == 0u) ? lse_exact : ((p.mode == 1u) ? z_i : z_m);\n"
"            float rel_gap = max(exp(min(z_ub - z_m, 30.0f)) - exp(z_i - z_m), 0.0f);\n"
"            if (p.mode == 3u) {\n"
"                drill = (rel_gap > p.rel_tol) && (cur_opened < p.max_pages) && (tot_rem > 0u) && (next_step_k > 0u);\n"
"            }\n"
"            out_floats[b * 8u + 0u] = z_prim;\n"
"            out_floats[b * 8u + 1u] = tot_rows;\n"
"            out_floats[b * 8u + 3u] = z_i;\n"
"            out_floats[b * 8u + 4u] = z_m;\n"
"            out_floats[b * 8u + 5u] = z_ub;\n"
"            out_floats[b * 8u + 6u] = rel_gap;\n"
"        }\n"
"\n"
"        uint k_add = 0u;\n"
"        if (drill) {\n"
"            uint max_allow = (is_spec != 0u) ? tot_rem : min(tot_rem, p.max_pages - cur_opened);\n"
"            k_add = min(next_step_k, max_allow);\n"
"        }\n"
"        sel_counts[b * 8u + 2u] = (k_add > 0u) ? 1u : 0u;\n"
"        sm_u[12u] = k_add;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint k_add = sm_u[12u];\n"
"    if (k_add == 0u) {\n"
"        if (tid == 0u) sel_counts[b * 8u + 0u] = 0u;\n"
"        return;\n"
"    }\n"
"\n"
"    float tau = find_topk_threshold_256t(gap_reg, cold_reg, EPV_PPT, k_add, tid, lane, sg_id, sm_f, sm_u);\n"
"    if (tid == 0u) {\n"
"        atomic_store_explicit(&cnt_gt, 0u, memory_order_relaxed);\n"
"        atomic_store_explicit(&cnt_eq, 0u, memory_order_relaxed);\n"
"        atomic_store_explicit(&out_pos, 0u, memory_order_relaxed);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"        if (cold_reg[i] && gap_reg[i] > tau) {\n"
"            uint gt_idx = atomic_fetch_add_explicit(&cnt_gt, 1u, memory_order_relaxed);\n"
"            if (gt_idx < k_add) {\n"
"                uint pos = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);\n"
"                sel_pages[b * p.C + pos] = cid_reg[i];\n"
"                active_mask[b * p.C + cid_reg[i]] = 1u;\n"
"            }\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint have_gt = atomic_load_explicit(&cnt_gt, memory_order_relaxed);\n"
"    if (have_gt < k_add) {\n"
"        uint need_ties = k_add - have_gt;\n"
"        for (uint i = 0u; i < EPV_PPT; ++i) {\n"
"            if (cold_reg[i] && gap_reg[i] == tau) {\n"
"                uint eq_idx = atomic_fetch_add_explicit(&cnt_eq, 1u, memory_order_relaxed);\n"
"                if (eq_idx < need_ties) {\n"
"                    uint pos = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);\n"
"                    sel_pages[b * p.C + pos] = cid_reg[i];\n"
"                    active_mask[b * p.C + cid_reg[i]] = 1u;\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        uint k_opened = min(atomic_load_explicit(&out_pos, memory_order_relaxed), k_add);\n"
"        sel_counts[b * 8u + 0u] = k_opened;\n"
"        sel_counts[b * 8u + 3u] += k_opened;\n"
"    }\n"
"}\n"
"\n"
"/* ============================================================================\n"
" * Reference Baseline: Native Metal Dense GEMV + Argmax + LSE\n"
" * ============================================================================ */\n"
"kernel void k_dense_gemv_p1(\n"
"    device const float*   h_in        [[buffer(0)]],\n"
"    device const epv_w_t* W_pages     [[buffer(1)]],\n"
"    device const float4*  tok_bounds  [[buffer(2)]],\n"
"    device const int*     page_to_voc [[buffer(3)]],\n"
"    device float4*        partials    [[buffer(4)]],\n"
"    device int*           part_vids   [[buffer(5)]],\n"
"    constant EpvParams&   p           [[buffer(6)]],\n"
"    uint2                 tg_id       [[threadgroup_position_in_grid]],\n"
"    uint                  tid         [[thread_index_in_threadgroup]],\n"
"    uint                  lane        [[thread_index_in_simdgroup]],\n"
"    uint                  sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint tg_x = tg_id.x;\n"
"    uint b    = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    threadgroup float sh_h[EPV_SH_D];\n"
"    threadgroup float sm_l[8];\n"
"    threadgroup int   sm_id[8];\n"
"    threadgroup float sm_lse[8];\n"
"\n"
"    for (uint j = tid; j < p.D; j += 256u) sh_h[j] = h_in[b * p.D + j] * p.inv_T;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint total_slots = p.C * p.B_V;\n"
"    uint sg_global = tg_x * 8u + sg_id;\n"
"    uint sg_stride = 256u * 8u;\n"
"    float best_l = -INFINITY;\n"
"    int   best_id = 0x7fffffff;\n"
"    float loc_lse = -INFINITY;\n"
"\n"
"    for (uint slot = sg_global; slot < total_slots; slot += sg_stride) {\n"
"        int vid = page_to_voc[slot];\n"
"        if (vid < 0) continue;\n"
"        float dot = dot_row_simd32(W_pages + ulong(slot) * ulong(p.D), sh_h, lane, p.D);\n"
"        if (lane == 0u) {\n"
"            float lg = dot + tok_bounds[slot].w * p.inv_T;\n"
"            loc_lse = logaddexp_f32(loc_lse, lg);\n"
"            if (lg > best_l || (lg == best_l && vid < best_id)) {\n"
"                best_l = lg;\n"
"                best_id = vid;\n"
"            }\n"
"        }\n"
"    }\n"
"    if (lane == 0u) {\n"
"        sm_l[sg_id] = best_l;\n"
"        sm_id[sg_id] = best_id;\n"
"        sm_lse[sg_id] = loc_lse;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float gl = -INFINITY;\n"
"        int   gid = 0x7fffffff;\n"
"        float glse = -INFINITY;\n"
"        for (uint w = 0u; w < 8u; ++w) {\n"
"            glse = logaddexp_f32(glse, sm_lse[w]);\n"
"            if (sm_l[w] > gl || (sm_l[w] == gl && sm_id[w] < gid)) {\n"
"                gl = sm_l[w];\n"
"                gid = sm_id[w];\n"
"            }\n"
"        }\n"
"        partials[b * 256u + tg_x] = float4(gl, glse, 0.0f, 0.0f);\n"
"        part_vids[b * 256u + tg_x] = gid;\n"
"    }\n"
"}\n"
"\n"
"kernel void k_dense_gemv_p2(\n"
"    device const float4* partials    [[buffer(0)]],\n"
"    device const int*    part_vids   [[buffer(1)]],\n"
"    device int*          out_ints    [[buffer(2)]],\n"
"    device float*        out_floats  [[buffer(3)]],\n"
"    constant EpvParams&  p           [[buffer(4)]],\n"
"    uint2                tg_id       [[threadgroup_position_in_grid]],\n"
"    uint                 tid         [[thread_index_in_threadgroup]],\n"
"    uint                 lane        [[thread_index_in_simdgroup]],\n"
"    uint                 sg_id       [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b = tg_id.y;\n"
"    if (b >= p.B) return;\n"
"    threadgroup float sm_l[8];\n"
"    threadgroup int   sm_id[8];\n"
"    threadgroup float sm_lse[8];\n"
"\n"
"    float4 pt = partials[b * 256u + tid];\n"
"    float lg  = pt.x;\n"
"    float lse = pt.y;\n"
"    int   vid = part_vids[b * 256u + tid];\n"
"\n"
"    float sg_l = simd_max(lg);\n"
"    int   sg_vid = simd_min((lg == sg_l) ? vid : 0x7fffffff);\n"
"    float sg_m = simd_max(lse);\n"
"    float sg_s = (sg_m > -1e30f) ? simd_sum((lse > -1e30f) ? exp(lse - sg_m) : 0.0f) : 0.0f;\n"
"    if (lane == 0u) {\n"
"        sm_l[sg_id] = sg_l;\n"
"        sm_id[sg_id] = sg_vid;\n"
"        sm_lse[sg_id] = (sg_m > -1e30f) ? (sg_m + log(max(sg_s, 1e-38f))) : -INFINITY;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float best_l = -INFINITY;\n"
"        int   best_v = 0x7fffffff;\n"
"        float tot_lse = -INFINITY;\n"
"        for (uint w = 0u; w < 8u; ++w) {\n"
"            tot_lse = logaddexp_f32(tot_lse, sm_lse[w]);\n"
"            if (sm_l[w] > best_l || (sm_l[w] == best_l && sm_id[w] < best_v)) {\n"
"                best_l = sm_l[w];\n"
"                best_v = sm_id[w];\n"
"            }\n"
"        }\n"
"        out_ints[b * 4u + 0u]   = best_v;\n"
"        out_floats[b * 8u + 0u] = best_l;\n"
"        out_floats[b * 8u + 1u] = tot_lse;\n"
"    }\n"
"}\n";

/* ============================================================================
 * Host Objective-C Context & Single-Command-Buffer Dispatchers
 * ============================================================================ */

typedef struct {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         queue;
    id<MTLLibrary>              library;

    id<MTLComputePipelineState> pso_prep_fused;
    id<MTLComputePipelineState> pso_fused_stage1_top1;
    id<MTLComputePipelineState> pso_moments_full;
    id<MTLComputePipelineState> pso_sketch_bounds;
    id<MTLComputePipelineState> pso_seed_compact_top1;
    id<MTLComputePipelineState> pso_sparse_verify_top1;
    id<MTLComputePipelineState> pso_reduce_top1_final;
    id<MTLComputePipelineState> pso_select_init_im;
    id<MTLComputePipelineState> pso_eval_wave_lse;
    id<MTLComputePipelineState> pso_rebound_schedule;
    id<MTLComputePipelineState> pso_dense_p1;
    id<MTLComputePipelineState> pso_dense_p2;

    uint32_t V;
    uint32_t D;
    uint32_t C;
    uint32_t B_V;
    uint32_t r_sub;
    uint32_t r_cov;
    uint32_t n_tri;
    uint32_t w_dtype;
    float    ieee_eps;

    /* Persistent model buffers */
    id<MTLBuffer> buf_W_pages;
    id<MTLBuffer> buf_Z_pages_T;
    id<MTLBuffer> buf_tok_bounds;
    id<MTLBuffer> buf_page_to_voc;
    id<MTLBuffer> buf_vocab_flat;
    id<MTLBuffer> buf_P_sub_T;
    id<MTLBuffer> buf_centroids;
    id<MTLBuffer> buf_page_meta;
    id<MTLBuffer> buf_band_vmean;
    id<MTLBuffer> buf_cov_packed;

    /* Reusable scratch buffers for up to EPV_MAX_BATCH = 16 */
    id<MTLBuffer> buf_h_in;
    id<MTLBuffer> buf_h_sub;
    id<MTLBuffer> buf_h_norms;
    id<MTLBuffer> buf_h0_tri;
    id<MTLBuffer> buf_mean_rad;
    id<MTLBuffer> buf_tok_ub;
    id<MTLBuffer> buf_tok_lb;
    id<MTLBuffer> buf_page_stats;
    id<MTLBuffer> buf_page_lub_sk;
    id<MTLBuffer> buf_active_mask;
    id<MTLBuffer> buf_sel_pages;
    id<MTLBuffer> buf_sel_counts;
    id<MTLBuffer> buf_sel_floats;
    id<MTLBuffer> buf_partials;
    id<MTLBuffer> buf_part_vids;
    id<MTLBuffer> buf_draft_ids;
    id<MTLBuffer> buf_q_probs;
    id<MTLBuffer> buf_u_draws;
    id<MTLBuffer> buf_out_ints;
    id<MTLBuffer> buf_out_floats;
} EpvMetalCtx;

static id<MTLComputePipelineState> compile_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[epv_metal] Missing Metal function: %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[epv_metal] PSO error (%s): %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    return pso;
}

static void release_ctx_objects(EpvMetalCtx *ctx) {
    if (!ctx) return;
    ctx->buf_W_pages     = nil;
    ctx->buf_Z_pages_T   = nil;
    ctx->buf_tok_bounds  = nil;
    ctx->buf_page_to_voc = nil;
    ctx->buf_vocab_flat  = nil;
    ctx->buf_P_sub_T     = nil;
    ctx->buf_centroids   = nil;
    ctx->buf_page_meta   = nil;
    ctx->buf_band_vmean  = nil;
    ctx->buf_cov_packed  = nil;
    ctx->buf_h_in        = nil;
    ctx->buf_h_sub       = nil;
    ctx->buf_h_norms     = nil;
    ctx->buf_h0_tri      = nil;
    ctx->buf_mean_rad    = nil;
    ctx->buf_tok_ub      = nil;
    ctx->buf_tok_lb      = nil;
    ctx->buf_page_stats  = nil;
    ctx->buf_page_lub_sk = nil;
    ctx->buf_active_mask = nil;
    ctx->buf_sel_pages   = nil;
    ctx->buf_sel_counts  = nil;
    ctx->buf_sel_floats  = nil;
    ctx->buf_partials    = nil;
    ctx->buf_part_vids   = nil;
    ctx->buf_draft_ids   = nil;
    ctx->buf_q_probs     = nil;
    ctx->buf_u_draws     = nil;
    ctx->buf_out_ints    = nil;
    ctx->buf_out_floats  = nil;

    ctx->pso_prep_fused         = nil;
    ctx->pso_fused_stage1_top1  = nil;
    ctx->pso_moments_full       = nil;
    ctx->pso_sketch_bounds      = nil;
    ctx->pso_seed_compact_top1  = nil;
    ctx->pso_sparse_verify_top1 = nil;
    ctx->pso_reduce_top1_final  = nil;
    ctx->pso_select_init_im     = nil;
    ctx->pso_eval_wave_lse      = nil;
    ctx->pso_rebound_schedule   = nil;
    ctx->pso_dense_p1           = nil;
    ctx->pso_dense_p2           = nil;

    ctx->library = nil;
    ctx->queue   = nil;
    ctx->device  = nil;
}

int epv_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return (dev != nil) ? 1 : 0;
    }
}

void *epv_metal_create(
    uint32_t V,
    uint32_t D,
    uint32_t C,
    uint32_t B_V,
    uint32_t r_sub,
    uint32_t r_cov,
    uint32_t w_dtype,         /* 0 = BF16 (2 B/elem), 1 = FP32 (4 B/elem) */
    float    ieee_eps,
    const uint16_t *Z_pages_T,
    const float    *tok_bounds_f4,
    const int32_t  *page_to_voc,
    const int32_t  *vocab_flat,
    const float    *P_sub_T,
    const float    *centroids,
    const float    *page_meta_12,
    const float    *band_vmean_2,
    const float    *cov_packed
) {
    @autoreleasepool {
        if (D < 4u || D > 6656u || B_V < 1u || B_V > 128u || r_sub < 1u || r_sub > 128u ||
            r_cov < 1u || r_cov > 64u || C < 1u || C > 4096u || w_dtype > 1u) {
            fprintf(
                stderr,
                "[epv_metal] Unsupported dims D=%u B_V=%u r_sub=%u r_cov=%u C=%u w_dtype=%u\n",
                D, B_V, r_sub, r_cov, C, w_dtype
            );
            return NULL;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;

        uint32_t sh_d = (D + 63u) & ~63u;
        if (sh_d < 256u) sh_d = 256u;
        uint32_t ppt = (C + 255u) / 256u;
        if (ppt < 1u) ppt = 1u;
        uint32_t is_bf16 = (w_dtype == 0u) ? 1u : 0u;

        NSString *header = [NSString stringWithFormat:
            @"#define EPV_SH_D %uu\n#define EPV_PPT %uu\n#define EPV_W_BF16 %uu\n",
            sh_d, ppt, is_bf16
        ];
        NSString *fullSource = [header stringByAppendingString:kEpvMetalShaderBody];

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:fullSource options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[epv_metal] Shader compile failed: %s\n", [[err localizedDescription] UTF8String]);
            return NULL;
        }

        EpvMetalCtx *ctx = (EpvMetalCtx *)calloc(1, sizeof(EpvMetalCtx));
        if (!ctx) return NULL;
        ctx->device   = dev;
        ctx->queue    = [dev newCommandQueue];
        ctx->library  = lib;
        ctx->V        = V;
        ctx->D        = D;
        ctx->C        = C;
        ctx->B_V      = B_V;
        ctx->r_sub    = r_sub;
        ctx->r_cov    = r_cov;
        ctx->n_tri    = (r_cov * (r_cov + 1u)) / 2u;
        ctx->w_dtype  = w_dtype;
        ctx->ieee_eps = ieee_eps;

        ctx->pso_prep_fused         = compile_pso(dev, lib, @"k_prep_query_fused");
        ctx->pso_fused_stage1_top1  = compile_pso(dev, lib, @"k_fused_stage1_top1");
        ctx->pso_moments_full       = compile_pso(dev, lib, @"k_page_moments_full");
        ctx->pso_sketch_bounds      = compile_pso(dev, lib, @"k_sketch_and_page_bounds");
        ctx->pso_seed_compact_top1  = compile_pso(dev, lib, @"k_seed_and_compact_top1");
        ctx->pso_sparse_verify_top1 = compile_pso(dev, lib, @"k_sparse_verify_top1");
        ctx->pso_reduce_top1_final  = compile_pso(dev, lib, @"k_reduce_top1_final");
        ctx->pso_select_init_im     = compile_pso(dev, lib, @"k_select_initial_pages_im");
        ctx->pso_eval_wave_lse      = compile_pso(dev, lib, @"k_eval_wave_pages_lse");
        ctx->pso_rebound_schedule   = compile_pso(dev, lib, @"k_rebound_and_schedule_wave");
        ctx->pso_dense_p1           = compile_pso(dev, lib, @"k_dense_gemv_p1");
        ctx->pso_dense_p2           = compile_pso(dev, lib, @"k_dense_gemv_p2");

        if (!ctx->pso_prep_fused || !ctx->pso_fused_stage1_top1 ||
            !ctx->pso_moments_full || !ctx->pso_sketch_bounds || !ctx->pso_seed_compact_top1 ||
            !ctx->pso_sparse_verify_top1 || !ctx->pso_reduce_top1_final || !ctx->pso_select_init_im ||
            !ctx->pso_eval_wave_lse || !ctx->pso_rebound_schedule || !ctx->pso_dense_p1 || !ctx->pso_dense_p2) {
            release_ctx_objects(ctx);
            free(ctx);
            return NULL;
        }

        MTLResourceOptions sh = MTLResourceStorageModeShared;
        size_t w_elem_bytes = (w_dtype == 0u) ? sizeof(uint16_t) : sizeof(float);
        size_t w_bytes = (size_t)C * (size_t)B_V * (size_t)D * w_elem_bytes;
        ctx->buf_W_pages     = [dev newBufferWithLength:w_bytes options:sh];
        ctx->buf_Z_pages_T   = [dev newBufferWithBytes:Z_pages_T length:(size_t)C * r_sub * B_V * sizeof(uint16_t) options:sh];
        ctx->buf_tok_bounds  = [dev newBufferWithBytes:tok_bounds_f4 length:(size_t)C * B_V * 4u * sizeof(float) options:sh];
        ctx->buf_page_to_voc = [dev newBufferWithBytes:page_to_voc length:(size_t)C * B_V * sizeof(int32_t) options:sh];
        ctx->buf_vocab_flat  = [dev newBufferWithBytes:vocab_flat length:(size_t)V * sizeof(int32_t) options:sh];
        ctx->buf_P_sub_T     = [dev newBufferWithBytes:P_sub_T length:(size_t)r_sub * D * sizeof(float) options:sh];
        ctx->buf_centroids   = centroids
            ? [dev newBufferWithBytes:centroids length:(size_t)C * D * sizeof(float) options:sh]
            : [dev newBufferWithLength:(size_t)C * D * sizeof(float) options:sh];
        ctx->buf_page_meta   = page_meta_12
            ? [dev newBufferWithBytes:page_meta_12 length:(size_t)C * 12u * sizeof(float) options:sh]
            : [dev newBufferWithLength:(size_t)C * 12u * sizeof(float) options:sh];
        ctx->buf_band_vmean  = band_vmean_2
            ? [dev newBufferWithBytes:band_vmean_2 length:(size_t)C * 2u * sizeof(float) options:sh]
            : [dev newBufferWithLength:(size_t)C * 2u * sizeof(float) options:sh];
        ctx->buf_cov_packed  = cov_packed
            ? [dev newBufferWithBytes:cov_packed length:(size_t)C * ctx->n_tri * sizeof(float) options:sh]
            : [dev newBufferWithLength:(size_t)C * ctx->n_tri * sizeof(float) options:sh];

        size_t MB = EPV_MAX_BATCH;
        ctx->buf_h_in        = [dev newBufferWithLength:MB * D * sizeof(float) options:sh];
        ctx->buf_h_sub       = [dev newBufferWithLength:MB * 128u * sizeof(float) options:sh];
        ctx->buf_h_norms     = [dev newBufferWithLength:MB * 8u * sizeof(float) options:sh];
        ctx->buf_h0_tri      = [dev newBufferWithLength:MB * 2080u * sizeof(float) options:sh];
        ctx->buf_mean_rad    = [dev newBufferWithLength:MB * C * 4u * sizeof(float) options:sh];
        ctx->buf_tok_ub      = [dev newBufferWithLength:MB * C * 128u * sizeof(float) options:sh];
        ctx->buf_tok_lb      = [dev newBufferWithLength:MB * C * 128u * sizeof(float) options:sh];
        ctx->buf_page_stats  = [dev newBufferWithLength:MB * C * 8u * sizeof(float) options:sh];
        ctx->buf_page_lub_sk = [dev newBufferWithLength:MB * C * sizeof(float) options:sh];
        ctx->buf_active_mask = [dev newBufferWithLength:MB * C * sizeof(uint8_t) options:sh];
        ctx->buf_sel_pages   = [dev newBufferWithLength:MB * C * sizeof(uint32_t) options:sh];
        ctx->buf_sel_counts  = [dev newBufferWithLength:MB * 8u * sizeof(uint32_t) options:sh];
        ctx->buf_sel_floats  = [dev newBufferWithLength:MB * 8u * sizeof(float) options:sh];
        ctx->buf_partials    = [dev newBufferWithLength:MB * 256u * 4u * sizeof(float) options:sh];
        ctx->buf_part_vids   = [dev newBufferWithLength:MB * 256u * sizeof(int32_t) options:sh];
        ctx->buf_draft_ids   = [dev newBufferWithLength:MB * sizeof(int32_t) options:sh];
        ctx->buf_q_probs     = [dev newBufferWithLength:MB * sizeof(float) options:sh];
        ctx->buf_u_draws     = [dev newBufferWithLength:MB * sizeof(float) options:sh];
        ctx->buf_out_ints    = [dev newBufferWithLength:MB * 4u * sizeof(int32_t) options:sh];
        ctx->buf_out_floats  = [dev newBufferWithLength:MB * 8u * sizeof(float) options:sh];

        if (!ctx->buf_W_pages || !ctx->buf_Z_pages_T || !ctx->buf_centroids ||
            !ctx->buf_page_meta || !ctx->buf_band_vmean || !ctx->buf_cov_packed || !ctx->buf_out_floats) {
            release_ctx_objects(ctx);
            free(ctx);
            return NULL;
        }

        return (void *)ctx;
    }
}

void *epv_metal_w_pages_ptr(void *handle) {
    EpvMetalCtx *ctx = (EpvMetalCtx *)handle;
    return (ctx && ctx->buf_W_pages) ? [ctx->buf_W_pages contents] : NULL;
}

void epv_metal_set_page_envelopes(
    void        *handle,
    const float *centroids,
    const float *page_meta_12,
    const float *band_vmean_2,
    const float *cov_packed
) {
    EpvMetalCtx *ctx = (EpvMetalCtx *)handle;
    if (!ctx) return;
    if (centroids && ctx->buf_centroids) {
        memcpy([ctx->buf_centroids contents], centroids, (size_t)ctx->C * ctx->D * sizeof(float));
    }
    if (page_meta_12 && ctx->buf_page_meta) {
        memcpy([ctx->buf_page_meta contents], page_meta_12, (size_t)ctx->C * 12u * sizeof(float));
    }
    if (band_vmean_2 && ctx->buf_band_vmean) {
        memcpy([ctx->buf_band_vmean contents], band_vmean_2, (size_t)ctx->C * 2u * sizeof(float));
    }
    if (cov_packed && ctx->buf_cov_packed) {
        memcpy([ctx->buf_cov_packed contents], cov_packed, (size_t)ctx->C * ctx->n_tri * sizeof(float));
    }
}

uint64_t epv_metal_allocated_bytes(void *handle) {
    EpvMetalCtx *ctx = (EpvMetalCtx *)handle;
    if (!ctx) return 0ull;
    uint64_t total = 0ull;
    id<MTLBuffer> bufs[] = {
        ctx->buf_W_pages, ctx->buf_Z_pages_T, ctx->buf_tok_bounds, ctx->buf_page_to_voc,
        ctx->buf_vocab_flat, ctx->buf_P_sub_T, ctx->buf_centroids, ctx->buf_page_meta,
        ctx->buf_band_vmean, ctx->buf_cov_packed
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) {
        if (bufs[i]) total += (uint64_t)[bufs[i] length];
    }
    return total;
}

void epv_metal_destroy(void *handle) {
    @autoreleasepool {
        if (!handle) return;
        EpvMetalCtx *ctx = (EpvMetalCtx *)handle;
        release_ctx_objects(ctx);
        free(ctx);
    }
}

/* ----------------------------------------------------------------------------
 * 1. Fused Single-Command-Buffer Certified Exact `Top-1` Early-Exit
 * ---------------------------------------------------------------------------- */
int epv_metal_certified_top1(
    void        *handle,
    const float *h_f32,
    uint32_t     B,
    int32_t     *out_ids,
    float       *out_logits,
    float       *out_rows_read
) {
    @autoreleasepool {
        EpvMetalCtx *ctx = (EpvMetalCtx *)handle;
        if (!ctx || B == 0u) return -1;
        if (B > EPV_MAX_BATCH) {
            for (uint32_t lo = 0u; lo < B; lo += EPV_MAX_BATCH) {
                uint32_t nb = (B - lo < EPV_MAX_BATCH) ? (B - lo) : EPV_MAX_BATCH;
                int rc = epv_metal_certified_top1(
                    handle, h_f32 + (size_t)lo * ctx->D, nb,
                    out_ids + lo, out_logits + lo, out_rows_read + lo
                );
                if (rc != 0) return rc;
            }
            return 0;
        }

        memcpy([ctx->buf_h_in contents], h_f32, (size_t)B * ctx->D * sizeof(float));

        EpvParams p;
        memset(&p, 0, sizeof(p));
        p.V        = ctx->V;
        p.D        = ctx->D;
        p.C        = ctx->C;
        p.B_V      = ctx->B_V;
        p.r_sub    = ctx->r_sub;
        p.r_cov    = ctx->r_cov;
        p.n_tri    = 0u;
        p.B        = B;
        p.inv_T    = 1.0f;
        p.ieee_eps = ctx->ieee_eps;
        p.tie_eps  = 1e-4f;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:ctx->pso_prep_fused];
        [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_P_sub_T offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_h_sub offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_h_norms offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_h0_tri offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx->pso_fused_stage1_top1];
        [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_h_sub offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_h_norms offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_centroids offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_page_meta offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_Z_pages_T offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_tok_bounds offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_page_to_voc offset:0 atIndex:7];
        [enc setBuffer:ctx->buf_tok_ub offset:0 atIndex:8];
        [enc setBuffer:ctx->buf_page_stats offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(ctx->C, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx->pso_seed_compact_top1];
        [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_W_pages offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_tok_bounds offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_page_to_voc offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_page_stats offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_sel_pages offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_sel_counts offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_sel_floats offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx->pso_sparse_verify_top1];
        [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_W_pages offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_tok_bounds offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_page_to_voc offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_tok_ub offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_sel_pages offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_sel_counts offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_sel_floats offset:0 atIndex:7];
        [enc setBuffer:ctx->buf_partials offset:0 atIndex:8];
        [enc setBuffer:ctx->buf_part_vids offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(EPV_SPARSE_TGS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx->pso_reduce_top1_final];
        [enc setBuffer:ctx->buf_sel_counts offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_sel_floats offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_partials offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_part_vids offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_out_ints offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_out_floats offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        const int32_t *oi = (const int32_t *)[ctx->buf_out_ints contents];
        const float   *of = (const float *)[ctx->buf_out_floats contents];
        for (uint32_t b = 0u; b < B; ++b) {
            out_ids[b]       = oi[b * 4u + 0u];
            out_logits[b]    = of[b * 8u + 0u];
            out_rows_read[b] = of[b * 8u + 1u];
        }
        return 0;
    }
}

/* Shared helper encoding Stage 1+2+3+Waves into ONE command buffer */
static int run_im_sandwich_pipeline(
    EpvMetalCtx   *ctx,
    const float   *h_f32,
    uint32_t       B,
    uint32_t       mode,
    uint32_t       top_k_pages,
    float          temperature,
    float          rel_tol,
    uint32_t       max_pages,
    uint32_t       step_pages,
    uint32_t       is_spec,
    const int32_t *draft_ids,
    const float   *q_probs,
    const float   *u_draws
) {
    memcpy([ctx->buf_h_in contents], h_f32, (size_t)B * ctx->D * sizeof(float));
    if (is_spec != 0u) {
        memcpy([ctx->buf_draft_ids contents], draft_ids, (size_t)B * sizeof(int32_t));
        memcpy([ctx->buf_q_probs contents], q_probs, (size_t)B * sizeof(float));
        memcpy([ctx->buf_u_draws contents], u_draws, (size_t)B * sizeof(float));
    }

    EpvParams p;
    memset(&p, 0, sizeof(p));
    p.V           = ctx->V;
    p.D           = ctx->D;
    p.C           = ctx->C;
    p.B_V         = ctx->B_V;
    p.r_sub       = ctx->r_sub;
    p.r_cov       = ctx->r_cov;
    p.n_tri       = ctx->n_tri;
    p.B           = B;
    p.mode        = mode;
    p.top_k_pages = top_k_pages;
    p.max_pages   = (max_pages > ctx->C) ? ctx->C : max_pages;
    p.step_pages  = (step_pages < 1u) ? 4u : step_pages;
    p.inv_T       = 1.0f / temperature;
    p.ieee_eps    = ctx->ieee_eps;
    p.rel_tol     = rel_tol;
    p.tie_eps     = 1e-4f;
    uint32_t one_flag = 1u;

    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

    [enc setComputePipelineState:ctx->pso_prep_fused];
    [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_P_sub_T offset:0 atIndex:1];
    [enc setBuffer:ctx->buf_h_sub offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_h_norms offset:0 atIndex:3];
    [enc setBuffer:ctx->buf_h0_tri offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx->pso_moments_full];
    [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_h_norms offset:0 atIndex:1];
    [enc setBuffer:ctx->buf_h0_tri offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_centroids offset:0 atIndex:3];
    [enc setBuffer:ctx->buf_page_meta offset:0 atIndex:4];
    [enc setBuffer:ctx->buf_band_vmean offset:0 atIndex:5];
    [enc setBuffer:ctx->buf_cov_packed offset:0 atIndex:6];
    [enc setBuffer:ctx->buf_mean_rad offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((ctx->C + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx->pso_sketch_bounds];
    [enc setBuffer:ctx->buf_h_sub offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_h_norms offset:0 atIndex:1];
    [enc setBuffer:ctx->buf_Z_pages_T offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_tok_bounds offset:0 atIndex:3];
    [enc setBuffer:ctx->buf_page_to_voc offset:0 atIndex:4];
    [enc setBuffer:ctx->buf_page_meta offset:0 atIndex:5];
    [enc setBuffer:ctx->buf_mean_rad offset:0 atIndex:6];
    [enc setBuffer:ctx->buf_tok_ub offset:0 atIndex:7];
    [enc setBuffer:ctx->buf_tok_lb offset:0 atIndex:8];
    [enc setBuffer:ctx->buf_page_stats offset:0 atIndex:9];
    [enc setBuffer:ctx->buf_page_lub_sk offset:0 atIndex:10];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc setBytes:&one_flag length:sizeof(one_flag) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(ctx->C, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:ctx->pso_select_init_im];
    [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_W_pages offset:0 atIndex:1];
    [enc setBuffer:ctx->buf_tok_bounds offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_vocab_flat offset:0 atIndex:3];
    [enc setBuffer:ctx->buf_page_stats offset:0 atIndex:4];
    [enc setBuffer:ctx->buf_draft_ids offset:0 atIndex:5];
    [enc setBuffer:ctx->buf_active_mask offset:0 atIndex:6];
    [enc setBuffer:ctx->buf_sel_pages offset:0 atIndex:7];
    [enc setBuffer:ctx->buf_sel_counts offset:0 atIndex:8];
    [enc setBuffer:ctx->buf_sel_floats offset:0 atIndex:9];
    [enc setBytes:&p length:sizeof(p) atIndex:10];
    [enc setBytes:&is_spec length:sizeof(is_spec) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    uint32_t n_waves = (mode == 3u) ? 6u : 1u;
    uint32_t spec_steps[6] = {
        p.step_pages,
        p.step_pages * 2u,
        p.step_pages * 4u,
        p.step_pages * 8u,
        ctx->C,
        0u
    };
    uint32_t part_steps[6] = {
        p.step_pages,
        p.step_pages * 2u,
        p.step_pages * 4u,
        p.step_pages * 8u,
        p.max_pages,
        0u
    };

    for (uint32_t w = 0u; w < n_waves; ++w) {
        uint32_t nxt_k = (w + 1u < n_waves) ? (is_spec ? spec_steps[w] : part_steps[w]) : 0u;

        [enc setComputePipelineState:ctx->pso_eval_wave_lse];
        [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_W_pages offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_tok_bounds offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_page_to_voc offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_sel_pages offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_sel_counts offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_partials offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(EPV_SPARSE_TGS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx->pso_rebound_schedule];
        [enc setBuffer:ctx->buf_h_norms offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_page_meta offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_mean_rad offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_page_stats offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_page_lub_sk offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_tok_ub offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_partials offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_q_probs offset:0 atIndex:7];
        [enc setBuffer:ctx->buf_u_draws offset:0 atIndex:8];
        [enc setBuffer:ctx->buf_active_mask offset:0 atIndex:9];
        [enc setBuffer:ctx->buf_sel_pages offset:0 atIndex:10];
        [enc setBuffer:ctx->buf_sel_counts offset:0 atIndex:11];
        [enc setBuffer:ctx->buf_sel_floats offset:0 atIndex:12];
        [enc setBuffer:ctx->buf_out_ints offset:0 atIndex:13];
        [enc setBuffer:ctx->buf_out_floats offset:0 atIndex:14];
        [enc setBytes:&p length:sizeof(p) atIndex:15];
        [enc setBytes:&is_spec length:sizeof(is_spec) atIndex:16];
        [enc setBytes:&w length:sizeof(w) atIndex:17];
        [enc setBytes:&nxt_k length:sizeof(nxt_k) atIndex:18];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    return 0;
}

int epv_metal_estimate_partition(
    void        *handle,
    const float *h_f32,
    uint32_t     B,
    uint32_t     mode,
    uint32_t     top_k_pages,
    float        temperature,
    float        rel_tol,
    uint32_t     max_pages,
    uint32_t     step_pages,
    float       *out_log_z_est,
    float       *out_log_z_i,
    float       *out_log_z_m,
    float       *out_log_z_ub,
    float       *out_rows_read,
    float       *out_rel_gap
) {
    @autoreleasepool {
        EpvMetalCtx *ctx = (EpvMetalCtx *)handle;
        if (!ctx || B == 0u) return -1;
        for (uint32_t lo = 0u; lo < B; lo += EPV_MAX_BATCH) {
            uint32_t nb = (B - lo < EPV_MAX_BATCH) ? (B - lo) : EPV_MAX_BATCH;
            int rc = run_im_sandwich_pipeline(
                ctx, h_f32 + (size_t)lo * ctx->D, nb, mode, top_k_pages,
                temperature, rel_tol, max_pages, step_pages, 0u, NULL, NULL, NULL
            );
            if (rc != 0) return rc;
            const float *of = (const float *)[ctx->buf_out_floats contents];
            for (uint32_t u = 0u; u < nb; ++u) {
                out_log_z_est[lo + u] = of[u * 8u + 0u];
                out_rows_read[lo + u] = of[u * 8u + 1u];
                out_log_z_i[lo + u]   = of[u * 8u + 3u];
                out_log_z_m[lo + u]   = of[u * 8u + 4u];
                out_log_z_ub[lo + u]  = of[u * 8u + 5u];
                out_rel_gap[lo + u]   = of[u * 8u + 6u];
            }
        }
        return 0;
    }
}

int epv_metal_verify_speculative(
    void          *handle,
    const float   *h_f32,
    const int32_t *draft_ids,
    const float   *q_probs,
    const float   *u_draws,
    uint32_t       B,
    uint32_t       mode,
    uint32_t       init_pages,
    float          temperature,
    uint32_t       step_pages,
    int32_t       *out_accepted,
    int32_t       *out_init_resolved,
    float         *out_accept_prob,
    float         *out_accept_prob_lb,
    float         *out_accept_prob_ub,
    float         *out_draft_logits,
    float         *out_rows_read
) {
    @autoreleasepool {
        EpvMetalCtx *ctx = (EpvMetalCtx *)handle;
        if (!ctx || B == 0u) return -1;
        for (uint32_t lo = 0u; lo < B; lo += EPV_MAX_BATCH) {
            uint32_t nb = (B - lo < EPV_MAX_BATCH) ? (B - lo) : EPV_MAX_BATCH;
            int rc = run_im_sandwich_pipeline(
                ctx, h_f32 + (size_t)lo * ctx->D, nb, mode, init_pages,
                temperature, 0.0f, ctx->C, step_pages, 1u,
                draft_ids + lo, q_probs + lo, u_draws + lo
            );
            if (rc != 0) return rc;
            const int32_t *oi = (const int32_t *)[ctx->buf_out_ints contents];
            const float   *of = (const float *)[ctx->buf_out_floats contents];
            for (uint32_t u = 0u; u < nb; ++u) {
                out_accepted[lo + u]       = oi[u * 4u + 1u];
                out_init_resolved[lo + u]  = oi[u * 4u + 2u];
                out_accept_prob[lo + u]    = of[u * 8u + 0u];
                out_rows_read[lo + u]      = of[u * 8u + 1u];
                out_draft_logits[lo + u]   = of[u * 8u + 2u];
                out_accept_prob_lb[lo + u] = of[u * 8u + 4u];
                out_accept_prob_ub[lo + u] = of[u * 8u + 6u];
            }
        }
        return 0;
    }
}

/* ----------------------------------------------------------------------------
 * 3. Native Metal Dense `[V, D]` GEMV + Argmax + LSE Reference Baseline
 * ---------------------------------------------------------------------------- */
int epv_metal_dense_gemv(
    void        *handle,
    const float *h_f32,
    uint32_t     B,
    float        temperature,
    int32_t     *out_top1_ids,
    float       *out_top1_logits,
    float       *out_log_z
) {
    @autoreleasepool {
        EpvMetalCtx *ctx = (EpvMetalCtx *)handle;
        if (!ctx || B == 0u) return -1;
        for (uint32_t lo = 0u; lo < B; lo += EPV_MAX_BATCH) {
            uint32_t nb = (B - lo < EPV_MAX_BATCH) ? (B - lo) : EPV_MAX_BATCH;
            memcpy([ctx->buf_h_in contents], h_f32 + (size_t)lo * ctx->D, (size_t)nb * ctx->D * sizeof(float));

            EpvParams p;
            memset(&p, 0, sizeof(p));
            p.V     = ctx->V;
            p.D     = ctx->D;
            p.C     = ctx->C;
            p.B_V   = ctx->B_V;
            p.B     = nb;
            p.inv_T = 1.0f / temperature;

            id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            [enc setComputePipelineState:ctx->pso_dense_p1];
            [enc setBuffer:ctx->buf_h_in offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_W_pages offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_tok_bounds offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_page_to_voc offset:0 atIndex:3];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:4];
            [enc setBuffer:ctx->buf_part_vids offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(EPV_DENSE_TGS, nb, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx->pso_dense_p2];
            [enc setBuffer:ctx->buf_partials offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_part_vids offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_out_ints offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_out_floats offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, nb, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const int32_t *oi = (const int32_t *)[ctx->buf_out_ints contents];
            const float   *of = (const float *)[ctx->buf_out_floats contents];
            for (uint32_t u = 0u; u < nb; ++u) {
                out_top1_ids[lo + u]    = oi[u * 4u + 0u];
                out_top1_logits[lo + u] = of[u * 8u + 0u];
                out_log_z[lo + u]       = of[u * 8u + 1u];
            }
        }
        return 0;
    }
}
