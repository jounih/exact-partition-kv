/*
 * e8_lut_kv_neon.c
 * ================
 * MIT License — Copyright (c) 2026 Jouni Helminen.
 *
 * Native C99 ARM64 NEON / Apple Accelerate Zero-Dequant 240-Root E8 Lattice KV Engine.
 *
 * Canonical 240-Root Ordering (W(E8) Antipodal Halving + Origin Code 240):
 *   - Codes 0..55   : 56 positive Type-I D8 half-roots (+e_a + e_b, +e_a - e_b for 0 <= a < b < 8).
 *   - Codes 56..119 : 64 positive Type-II coset half-roots (+1/2 on coord 0, +-1/2 on 1..7, even - count).
 *   - Codes 120..239: Exact antipodal partners r_{120 + h} = -r_h for h in 0..119.
 *   - Code  240     : Exact E8 lattice origin 0 in R^8 (Shell 0 Voronoi zeroing, 0 extra bits).
 *   - Codes 241..255: Zero-padded to 256 stride so LUT addressing uses exact shift (b << 8) + code.
 */
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

/* Pair lookup table PAIR_IDX[a][b] in 0..27 for 0 <= a < b < 8. */
static const int8_t PAIR_IDX[8][8] = {
    {-1,  0,  1,  2,  3,  4,  5,  6},
    {-1, -1,  7,  8,  9, 10, 11, 12},
    {-1, -1, -1, 13, 14, 15, 16, 17},
    {-1, -1, -1, -1, 18, 19, 20, 21},
    {-1, -1, -1, -1, -1, 22, 23, 24},
    {-1, -1, -1, -1, -1, -1, 25, 26},
    {-1, -1, -1, -1, -1, -1, -1, 27},
    {-1, -1, -1, -1, -1, -1, -1, -1}
};

/*
 * Build canonical [256, 8] E8 codebook table (0..239 = 240 roots of norm sqrt(2), 240..255 = 0).
 */
void e8_build_codebook_256x8(float* table_256x8) {
    memset(table_256x8, 0, sizeof(float) * 256 * 8);

    /* 1. 56 positive Type-I half-roots (0..55) */
    int idx = 0;
    for (int a = 0; a < 8; ++a) {
        for (int b = a + 1; b < 8; ++b) {
            float* r_plus = table_256x8 + (idx * 8);
            r_plus[a] = 1.0f;
            r_plus[b] = 1.0f;
            idx++;

            float* r_minus = table_256x8 + (idx * 8);
            r_minus[a] = 1.0f;
            r_minus[b] = -1.0f;
            idx++;
        }
    }

    /* 2. 64 positive Type-II half-roots (56..119): coord 0 = +0.5, mask6 encodes minus bits on coords 1..6 */
    for (int mask6 = 0; mask6 < 64; ++mask6) {
        float* r = table_256x8 + ((56 + mask6) * 8);
        r[0] = 0.5f;
        int neg_cnt = 0;
        for (int k = 1; k <= 6; ++k) {
            int is_neg = (mask6 >> (k - 1)) & 1;
            r[k] = is_neg ? -0.5f : 0.5f;
            neg_cnt += is_neg;
        }
        /* Even total number of minus signs fixes coord 7 */
        r[7] = (neg_cnt & 1) ? -0.5f : 0.5f;
    }

    /* 3. 120 antipodal negative half-roots (120..239) */
    for (int h = 0; h < 120; ++h) {
        const float* src = table_256x8 + (h * 8);
        float* dst = table_256x8 + ((120 + h) * 8);
        for (int k = 0; k < 8; ++k) {
            dst[k] = -src[k];
        }
    }
}

/*
 * Exact O(1) Conway-Sloane nearest 240-root finder for one 8D block x[0..7].
 * Returns canonical uint8 code in 0..239 and writes max_<r in Phi(E8)} <x, r> >= 0 to *best_dot_out.
 */
static inline uint8_t e8_nearest_root_o1(const float* x, float* best_dot_out) {
    float ax[8];
    int8_t sgn[8];
    float sum_abs = 0.0f;
    int neg_cnt = 0;

    int i1 = 0, i2 = 1, imin = 0;
    for (int k = 0; k < 8; ++k) {
        float v = x[k];
        /* Note: treat -0.0f as >= 0 */
        int is_neg = (v < 0.0f) ? 1 : 0;
        sgn[k] = is_neg ? -1 : 1;
        neg_cnt += is_neg;
        float av = is_neg ? -v : v;
        ax[k] = av;
        sum_abs += av;
        if (av < ax[imin]) {
            imin = k;
        }
    }

    /* Find top-2 largest |x_k| indices (i1 != i2) */
    if (ax[1] > ax[0]) {
        i1 = 1;
        i2 = 0;
    } else {
        i1 = 0;
        i2 = 1;
    }
    for (int k = 2; k < 8; ++k) {
        float av = ax[k];
        if (av > ax[i1]) {
            i2 = i1;
            i1 = k;
        } else if (av > ax[i2]) {
            i2 = k;
        }
    }

    float dot_type1 = ax[i1] + ax[i2];
    float dot_type2 = 0.5f * ((neg_cnt & 1) ? (sum_abs - 2.0f * ax[imin]) : sum_abs);

    if (dot_type1 >= dot_type2) {
        int a = (i1 < i2) ? i1 : i2;
        int b = (i1 < i2) ? i2 : i1;
        int sa = sgn[a];
        int sb = sgn[b];
        int pair_id = (int)PAIR_IDX[a][b];
        *best_dot_out = dot_type1;
        if (sa > 0) {
            return (uint8_t)(2 * pair_id + ((sb > 0) ? 0 : 1));
        } else {
            /* Flip both signs: (-sa = +1, -sb) -> antipodal +120 */
            return (uint8_t)(120 + 2 * pair_id + ((-sb > 0) ? 0 : 1));
        }
    } else {
        int8_t s2[8];
        for (int k = 0; k < 8; ++k) {
            s2[k] = sgn[k];
        }
        if (neg_cnt & 1) {
            s2[imin] = (int8_t)(-s2[imin]);
        }
        *best_dot_out = dot_type2;
        if (s2[0] > 0) {
            int mask6 = 0;
            for (int k = 1; k <= 6; ++k) {
                if (s2[k] < 0) {
                    mask6 |= (1 << (k - 1));
                }
            }
            return (uint8_t)(56 + mask6);
        } else {
            /* Flip all 8 signs: -s2[0] = +1, parity preserved */
            int mask6 = 0;
            for (int k = 1; k <= 6; ++k) {
                if ((-s2[k]) < 0) {
                    mask6 |= (1 << (k - 1));
                }
            }
            return (uint8_t)(120 + 56 + mask6);
        }
    }
}

/*
 * Fast O(1) batch encoder for 1-Shell E8 ({0} u Phi(E8) when allow_zero_code != 0)
 * with physical block-256 FP32/FP16 scale header + 1-byte uint8 per-token radial multiplier.
 *
 * Shapes:
 *   x_rot           : [T, d] float32 (d % 8 == 0)
 *   codes_out       : [T, d / 8] uint8
 *   u8_scales_out   : [T] uint8
 *   blk_scales_out  : [ceil(T / scale_block)] float32 (stored as FP16 in Python packed struct)
 */
void e8_encode_1shell_batch(
    const float* x_rot,
    int32_t T,
    int32_t d,
    int32_t scale_block,
    int32_t allow_zero_code,
    uint8_t* codes_out,
    uint8_t* u8_scales_out,
    float* blk_scales_out
) {
    const int32_t n_oct = d >> 3;
    float* raw_scales = (float*)malloc((size_t)T * sizeof(float));
    float* oct_dots = (float*)malloc((size_t)n_oct * sizeof(float));
    uint8_t* oct_codes = (uint8_t*)malloc((size_t)n_oct * sizeof(uint8_t));
    if (!raw_scales || !oct_dots || !oct_codes) {
        free(raw_scales);
        free(oct_dots);
        free(oct_codes);
        return;
    }

    for (int32_t t = 0; t < T; ++t) {
        const float* row = x_rot + (size_t)t * (size_t)d;
        uint8_t* crow = codes_out + (size_t)t * (size_t)n_oct;
        float sum_all = 0.0f;
        for (int32_t b = 0; b < n_oct; ++b) {
            float bd = 0.0f;
            oct_codes[b] = e8_nearest_root_o1(row + (b << 3), &bd);
            oct_dots[b] = bd;
            sum_all += bd;
        }
        float s = sum_all / (2.0f * (float)n_oct);
        if (allow_zero_code && s > 1e-12f) {
            /* 2-step exact Voronoi coordinate refinement over {0} u s * Phi(E8) */
            for (int iter = 0; iter < 2; ++iter) {
                float sum_act = 0.0f;
                int32_t cnt_act = 0;
                for (int32_t b = 0; b < n_oct; ++b) {
                    if (oct_dots[b] > s) {
                        sum_act += oct_dots[b];
                        cnt_act++;
                    }
                }
                s = (cnt_act > 0) ? (sum_act / (2.0f * (float)cnt_act)) : 0.0f;
            }
            for (int32_t b = 0; b < n_oct; ++b) {
                crow[b] = (oct_dots[b] > s && s > 1e-12f) ? oct_codes[b] : (uint8_t)240;
            }
        } else {
            for (int32_t b = 0; b < n_oct; ++b) {
                crow[b] = oct_codes[b];
            }
        }
        raw_scales[t] = (s > 0.0f) ? s : 0.0f;
    }

    /* Block-quantize raw_scales[t] -> blk_max * (u8 / 255.0f) */
    int32_t n_sblks = (T + scale_block - 1) / scale_block;
    for (int32_t sb = 0; sb < n_sblks; ++sb) {
        int32_t lo = sb * scale_block;
        int32_t hi = lo + scale_block;
        if (hi > T) hi = T;
        float smax = 0.0f;
        for (int32_t t = lo; t < hi; ++t) {
            if (raw_scales[t] > smax) smax = raw_scales[t];
        }
        blk_scales_out[sb] = smax;
        float inv = (smax > 1e-12f) ? (255.0f / smax) : 0.0f;
        for (int32_t t = lo; t < hi; ++t) {
            int32_t q = (int32_t)lrintf(raw_scales[t] * inv);
            if (q < 0) q = 0;
            if (q > 255) q = 255;
            u8_scales_out[t] = (uint8_t)q;
        }
    }

    free(raw_scales);
    free(oct_dots);
    free(oct_codes);
}

/*
 * Fast O(1) batch encoder for 2-Shell E8 (s1 * R1 + s2 * R2) with 1 pass of 2x2 Cramer refit.
 */
void e8_encode_2shell_batch(
    const float* x_rot,
    int32_t T,
    int32_t d,
    int32_t scale_block,
    uint8_t* codes1_out,
    uint8_t* codes2_out,
    uint8_t* u8_scales1_out,
    uint8_t* u8_scales2_out,
    float* blk_scales1_out,
    float* blk_scales2_out
) {
    float table[256 * 8];
    e8_build_codebook_256x8(table);

    const int32_t n_oct = d >> 3;
    float* s1_raw = (float*)malloc((size_t)T * sizeof(float));
    float* s2_raw = (float*)malloc((size_t)T * sizeof(float));
    float* resid = (float*)malloc((size_t)d * sizeof(float));
    if (!s1_raw || !s2_raw || !resid) {
        free(s1_raw);
        free(s2_raw);
        free(resid);
        return;
    }

    for (int32_t t = 0; t < T; ++t) {
        const float* row = x_rot + (size_t)t * (size_t)d;
        uint8_t* c1 = codes1_out + (size_t)t * (size_t)n_oct;
        uint8_t* c2 = codes2_out + (size_t)t * (size_t)n_oct;

        /* Shell 1 */
        float dot1_sum = 0.0f;
        int32_t act1 = 0;
        for (int32_t b = 0; b < n_oct; ++b) {
            float bd = 0.0f;
            c1[b] = e8_nearest_root_o1(row + (b << 3), &bd);
            dot1_sum += bd;
            act1++;
        }
        float s1 = dot1_sum / (2.0f * (float)act1);
        for (int32_t b = 0; b < n_oct; ++b) {
            const float* r1 = table + ((int)c1[b] << 3);
            const float* xb = row + (b << 3);
            float* rb = resid + (b << 3);
            for (int k = 0; k < 8; ++k) {
                rb[k] = xb[k] - s1 * r1[k];
            }
        }

        /* Shell 2 */
        float dot2_sum = 0.0f;
        for (int32_t b = 0; b < n_oct; ++b) {
            float bd = 0.0f;
            c2[b] = e8_nearest_root_o1(resid + (b << 3), &bd);
            dot2_sum += bd;
        }
        /* Joint 2x2 non-negative Cramer refit for (s1, s2) */
        float g11 = 2.0f * (float)n_oct;
        float g22 = 2.0f * (float)n_oct;
        float g12 = 0.0f;
        float rhs1 = 0.0f;
        float rhs2 = 0.0f;
        for (int32_t b = 0; b < n_oct; ++b) {
            const float* xb = row + (b << 3);
            const float* r1 = table + ((int)c1[b] << 3);
            const float* r2 = table + ((int)c2[b] << 3);
            for (int k = 0; k < 8; ++k) {
                g12 += r1[k] * r2[k];
                rhs1 += xb[k] * r1[k];
                rhs2 += xb[k] * r2[k];
            }
        }
        float det = g11 * g22 - g12 * g12;
        float s2 = 0.0f;
        if (det > 1e-6f) {
            float ns1 = (g22 * rhs1 - g12 * rhs2) / det;
            float ns2 = (-g12 * rhs1 + g11 * rhs2) / det;
            if (ns1 >= 0.0f && ns2 >= 0.0f) {
                s1 = ns1;
                s2 = ns2;
            } else {
                s2 = dot2_sum / (2.0f * (float)n_oct);
            }
        } else {
            s2 = dot2_sum / (2.0f * (float)n_oct);
        }
        s1_raw[t] = (s1 > 0.0f) ? s1 : 0.0f;
        s2_raw[t] = (s2 > 0.0f) ? s2 : 0.0f;
    }

    int32_t n_sblks = (T + scale_block - 1) / scale_block;
    for (int32_t sb = 0; sb < n_sblks; ++sb) {
        int32_t lo = sb * scale_block;
        int32_t hi = lo + scale_block;
        if (hi > T) hi = T;
        float m1 = 0.0f, m2 = 0.0f;
        for (int32_t t = lo; t < hi; ++t) {
            if (s1_raw[t] > m1) m1 = s1_raw[t];
            if (s2_raw[t] > m2) m2 = s2_raw[t];
        }
        blk_scales1_out[sb] = m1;
        blk_scales2_out[sb] = m2;
        float i1 = (m1 > 1e-12f) ? (255.0f / m1) : 0.0f;
        float i2 = (m2 > 1e-12f) ? (255.0f / m2) : 0.0f;
        for (int32_t t = lo; t < hi; ++t) {
            int32_t q1 = (int32_t)lrintf(s1_raw[t] * i1);
            int32_t q2 = (int32_t)lrintf(s2_raw[t] * i2);
            u8_scales1_out[t] = (uint8_t)(q1 < 0 ? 0 : (q1 > 255 ? 255 : q1));
            u8_scales2_out[t] = (uint8_t)(q2 < 0 ? 0 : (q2 > 255 ? 255 : q2));
        }
    }

    free(s1_raw);
    free(s2_raw);
    free(resid);
}

/*
 * Build 256-entry E8 LUT for a SINGLE 8D query octad q[0..7] using ONLY adds/subs + 120 antipodal symmetry!
 */
static inline void e8_build_octad_lut_256(const float* q, float* lut256) {
    /* 1. 56 Type-I positive half-roots: q[a] + q[b] and q[a] - q[b] (0 multiplies!) */
    int idx = 0;
    for (int a = 0; a < 8; ++a) {
        float qa = q[a];
        for (int b = a + 1; b < 8; ++b) {
            float qb = q[b];
            lut256[idx++] = qa + qb;
            lut256[idx++] = qa - qb;
        }
    }

    /* 2. 64 Type-II positive half-roots: 0.5 * (q[0] + sum_{k=1..6} +-q[k] + s7*q[7]) */
    float hq[8];
    for (int k = 0; k < 8; ++k) {
        hq[k] = 0.5f * q[k];
    }
    for (int mask6 = 0; mask6 < 64; ++mask6) {
        float s = hq[0];
        int neg_cnt = 0;
        for (int k = 1; k <= 6; ++k) {
            int is_neg = (mask6 >> (k - 1)) & 1;
            s += is_neg ? -hq[k] : hq[k];
            neg_cnt += is_neg;
        }
        s += (neg_cnt & 1) ? -hq[7] : hq[7];
        lut256[56 + mask6] = s;
    }

    /* 3. W(E8) antipodal partners 120..239 */
    for (int h = 0; h < 120; ++h) {
        lut256[120 + h] = -lut256[h];
    }
    /* 4. Origin code 240 + padding 241..255 */
    for (int z = 240; z < 256; ++z) {
        lut256[z] = 0.0f;
    }
}

void e8_precompute_query_lut(const float* q_rot, int32_t G, int32_t d, float* lut_out) {
    const int32_t n_oct = d >> 3;
    for (int32_t g = 0; g < G; ++g) {
        const float* qg = q_rot + (size_t)g * (size_t)d;
        float* lg = lut_out + (size_t)g * (size_t)(n_oct * 256);
        for (int32_t b = 0; b < n_oct; ++b) {
            e8_build_octad_lut_256(qg + (b << 3), lg + (b << 8));
        }
    }
}

/*
 * Worker slice for GQA / single-head Zero-Dequant 1-Shell E8 LUT scoring across token range [t_lo, t_hi).
 * Reads physical packed `codes` [T, n_oct], `u8_scales` [T], `blk_scales` [n_sblks] directly!
 */
static void score_1shell_range_impl(
    const float* lut_g_oct_256,   /* [G, n_oct, 256] */
    const float* lut_gqa4_tiles,  /* [(G/4), n_oct, 256, 4] if G >= 4 else NULL */
    const float* base_offsets,    /* [G] */
    const uint8_t* codes,
    const uint8_t* u8_scales,
    const float* blk_scales,
    int32_t scale_block,
    int32_t G,
    int32_t T,
    int32_t n_oct,
    int32_t t_lo,
    int32_t t_hi,
    float* scores_out             /* [G, T] */
) {
    const float inv255 = 1.0f / 255.0f;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    int32_t g4_end = (lut_gqa4_tiles != NULL) ? ((G >> 2) << 2) : 0;
    /* Process 4 GQA heads simultaneously per L1D-resident [n_oct, 256, 4] LUT tile! */
    for (int32_t g0 = 0; g0 < g4_end; g0 += 4) {
        const float* tile = lut_gqa4_tiles + (size_t)(g0 >> 2) * (size_t)(n_oct * 256 * 4);
        float32x4_t base_v = vld1q_f32(base_offsets + g0);
        float* out0 = scores_out + (size_t)(g0 + 0) * (size_t)T;
        float* out1 = scores_out + (size_t)(g0 + 1) * (size_t)T;
        float* out2 = scores_out + (size_t)(g0 + 2) * (size_t)T;
        float* out3 = scores_out + (size_t)(g0 + 3) * (size_t)T;

        int32_t t = t_lo;
        for (; t + 3 < t_hi; t += 4) {
            const uint8_t* c0 = codes + (size_t)(t + 0) * (size_t)n_oct;
            const uint8_t* c1 = codes + (size_t)(t + 1) * (size_t)n_oct;
            const uint8_t* c2 = codes + (size_t)(t + 2) * (size_t)n_oct;
            const uint8_t* c3 = codes + (size_t)(t + 3) * (size_t)n_oct;

            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f);
            float32x4_t acc3 = vdupq_n_f32(0.0f);

            for (int32_t b = 0; b < n_oct; ++b) {
                const float* tb = tile + ((size_t)b << 10); /* b * 256 * 4 */
                acc0 = vaddq_f32(acc0, vld1q_f32(tb + ((uint32_t)c0[b] << 2)));
                acc1 = vaddq_f32(acc1, vld1q_f32(tb + ((uint32_t)c1[b] << 2)));
                acc2 = vaddq_f32(acc2, vld1q_f32(tb + ((uint32_t)c2[b] << 2)));
                acc3 = vaddq_f32(acc3, vld1q_f32(tb + ((uint32_t)c3[b] << 2)));
            }

            float s0 = blk_scales[(t + 0) / scale_block] * ((float)u8_scales[t + 0] * inv255);
            float s1 = blk_scales[(t + 1) / scale_block] * ((float)u8_scales[t + 1] * inv255);
            float s2 = blk_scales[(t + 2) / scale_block] * ((float)u8_scales[t + 2] * inv255);
            float s3 = blk_scales[(t + 3) / scale_block] * ((float)u8_scales[t + 3] * inv255);

            float32x4_t r0 = vfmaq_n_f32(base_v, acc0, s0);
            float32x4_t r1 = vfmaq_n_f32(base_v, acc1, s1);
            float32x4_t r2 = vfmaq_n_f32(base_v, acc2, s2);
            float32x4_t r3 = vfmaq_n_f32(base_v, acc3, s3);

            /* 4x4 in-register transpose to coalesced contiguous row stores out[g][t..t+3]! */
            float32x4x2_t tr01 = vtrnq_f32(r0, r1);
            float32x4x2_t tr23 = vtrnq_f32(r2, r3);
            float32x4_t row_g0 = vcombine_f32(vget_low_f32(tr01.val[0]), vget_low_f32(tr23.val[0]));
            float32x4_t row_g1 = vcombine_f32(vget_low_f32(tr01.val[1]), vget_low_f32(tr23.val[1]));
            float32x4_t row_g2 = vcombine_f32(vget_high_f32(tr01.val[0]), vget_high_f32(tr23.val[0]));
            float32x4_t row_g3 = vcombine_f32(vget_high_f32(tr01.val[1]), vget_high_f32(tr23.val[1]));

            vst1q_f32(out0 + t, row_g0);
            vst1q_f32(out1 + t, row_g1);
            vst1q_f32(out2 + t, row_g2);
            vst1q_f32(out3 + t, row_g3);
        }
        for (; t < t_hi; ++t) {
            const uint8_t* ct = codes + (size_t)t * (size_t)n_oct;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int32_t b = 0; b < n_oct; ++b) {
                const float* tb = tile + ((size_t)b << 10);
                acc = vaddq_f32(acc, vld1q_f32(tb + ((uint32_t)ct[b] << 2)));
            }
            float st = blk_scales[t / scale_block] * ((float)u8_scales[t] * inv255);
            float32x4_t res = vfmaq_n_f32(base_v, acc, st);
            float tmp[4];
            vst1q_f32(tmp, res);
            out0[t] = tmp[0];
            out1[t] = tmp[1];
            out2[t] = tmp[2];
            out3[t] = tmp[3];
        }
    }
    int32_t g_rem_start = g4_end;
#else
    int32_t g_rem_start = 0;
#endif

    /* Remaining 1..3 heads (or G = 1 single-head fast 4x-token-unrolled L1D LUT loop) */
    for (int32_t g = g_rem_start; g < G; ++g) {
        const float* lg = lut_g_oct_256 + (size_t)g * (size_t)(n_oct * 256);
        const float base = base_offsets[g];
        float* out_g = scores_out + (size_t)g * (size_t)T;

        int32_t t = t_lo;
        for (; t + 3 < t_hi; t += 4) {
            const uint8_t* c0 = codes + (size_t)(t + 0) * (size_t)n_oct;
            const uint8_t* c1 = codes + (size_t)(t + 1) * (size_t)n_oct;
            const uint8_t* c2 = codes + (size_t)(t + 2) * (size_t)n_oct;
            const uint8_t* c3 = codes + (size_t)(t + 3) * (size_t)n_oct;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int32_t b = 0; b < n_oct; ++b) {
                const float* lb = lg + ((size_t)b << 8);
                a0 += lb[c0[b]];
                a1 += lb[c1[b]];
                a2 += lb[c2[b]];
                a3 += lb[c3[b]];
            }
            float s0 = blk_scales[(t + 0) / scale_block] * ((float)u8_scales[t + 0] * inv255);
            float s1 = blk_scales[(t + 1) / scale_block] * ((float)u8_scales[t + 1] * inv255);
            float s2 = blk_scales[(t + 2) / scale_block] * ((float)u8_scales[t + 2] * inv255);
            float s3 = blk_scales[(t + 3) / scale_block] * ((float)u8_scales[t + 3] * inv255);
            out_g[t + 0] = base + s0 * a0;
            out_g[t + 1] = base + s1 * a1;
            out_g[t + 2] = base + s2 * a2;
            out_g[t + 3] = base + s3 * a3;
        }
        for (; t < t_hi; ++t) {
            const uint8_t* ct = codes + (size_t)t * (size_t)n_oct;
            float acc = 0.0f;
            for (int32_t b = 0; b < n_oct; ++b) {
                acc += lg[((size_t)b << 8) + ct[b]];
            }
            float st = blk_scales[t / scale_block] * ((float)u8_scales[t] * inv255);
            out_g[t] = base + st * acc;
        }
    }
}

/*
 * Fast 8-head GQA tile [n_oct, 256, 8] worker over token slice [t_lo, t_hi).
 * Reads `codes[t, 0..n_oct-1]` ONCE across 8 GQA query heads (`Qwen4-35B` G=8, `Muse-30B` G=16)!
 */
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
static void score_1shell_gqa8_range(
    const float* lut_gqa8_tiles,  /* [(G/8), n_oct, 256, 8] */
    const float* base_offsets,    /* [G] */
    const uint8_t* codes,
    const uint8_t* u8_scales,
    const float* blk_scales,
    int32_t scale_block,
    int32_t n_tiles8,
    int32_t T,
    int32_t n_oct,
    int32_t t_lo,
    int32_t t_hi,
    float* scores_out             /* [G, T] */
) {
    const float inv255 = 1.0f / 255.0f;
    for (int32_t ti = 0; ti < n_tiles8; ++ti) {
        const int32_t g0 = ti * 8;
        const float* tile = lut_gqa8_tiles + (size_t)ti * (size_t)(n_oct * 256 * 8);
        float32x4_t base_lo = vld1q_f32(base_offsets + g0);
        float32x4_t base_hi = vld1q_f32(base_offsets + g0 + 4);

        int32_t t = t_lo;
        for (; t + 3 < t_hi; t += 4) {
            const uint8_t* c0 = codes + (size_t)(t + 0) * (size_t)n_oct;
            const uint8_t* c1 = codes + (size_t)(t + 1) * (size_t)n_oct;
            const uint8_t* c2 = codes + (size_t)(t + 2) * (size_t)n_oct;
            const uint8_t* c3 = codes + (size_t)(t + 3) * (size_t)n_oct;

            float32x4_t a0_lo = vdupq_n_f32(0.0f), a0_hi = vdupq_n_f32(0.0f);
            float32x4_t a1_lo = vdupq_n_f32(0.0f), a1_hi = vdupq_n_f32(0.0f);
            float32x4_t a2_lo = vdupq_n_f32(0.0f), a2_hi = vdupq_n_f32(0.0f);
            float32x4_t a3_lo = vdupq_n_f32(0.0f), a3_hi = vdupq_n_f32(0.0f);

            for (int32_t b = 0; b < n_oct; ++b) {
                const float* tb = tile + ((size_t)b << 11); /* b * 256 * 8 */
                const float* p0 = tb + ((uint32_t)c0[b] << 3);
                const float* p1 = tb + ((uint32_t)c1[b] << 3);
                const float* p2 = tb + ((uint32_t)c2[b] << 3);
                const float* p3 = tb + ((uint32_t)c3[b] << 3);

                a0_lo = vaddq_f32(a0_lo, vld1q_f32(p0));
                a0_hi = vaddq_f32(a0_hi, vld1q_f32(p0 + 4));
                a1_lo = vaddq_f32(a1_lo, vld1q_f32(p1));
                a1_hi = vaddq_f32(a1_hi, vld1q_f32(p1 + 4));
                a2_lo = vaddq_f32(a2_lo, vld1q_f32(p2));
                a2_hi = vaddq_f32(a2_hi, vld1q_f32(p2 + 4));
                a3_lo = vaddq_f32(a3_lo, vld1q_f32(p3));
                a3_hi = vaddq_f32(a3_hi, vld1q_f32(p3 + 4));
            }

            float s0 = blk_scales[(t + 0) / scale_block] * ((float)u8_scales[t + 0] * inv255);
            float s1 = blk_scales[(t + 1) / scale_block] * ((float)u8_scales[t + 1] * inv255);
            float s2 = blk_scales[(t + 2) / scale_block] * ((float)u8_scales[t + 2] * inv255);
            float s3 = blk_scales[(t + 3) / scale_block] * ((float)u8_scales[t + 3] * inv255);

            /* Transpose & store heads g0..g0+3 */
            {
                float32x4_t r0 = vfmaq_n_f32(base_lo, a0_lo, s0);
                float32x4_t r1 = vfmaq_n_f32(base_lo, a1_lo, s1);
                float32x4_t r2 = vfmaq_n_f32(base_lo, a2_lo, s2);
                float32x4_t r3 = vfmaq_n_f32(base_lo, a3_lo, s3);
                float32x4x2_t tr01 = vtrnq_f32(r0, r1);
                float32x4x2_t tr23 = vtrnq_f32(r2, r3);
                vst1q_f32(scores_out + (size_t)(g0 + 0) * (size_t)T + t,
                          vcombine_f32(vget_low_f32(tr01.val[0]), vget_low_f32(tr23.val[0])));
                vst1q_f32(scores_out + (size_t)(g0 + 1) * (size_t)T + t,
                          vcombine_f32(vget_low_f32(tr01.val[1]), vget_low_f32(tr23.val[1])));
                vst1q_f32(scores_out + (size_t)(g0 + 2) * (size_t)T + t,
                          vcombine_f32(vget_high_f32(tr01.val[0]), vget_high_f32(tr23.val[0])));
                vst1q_f32(scores_out + (size_t)(g0 + 3) * (size_t)T + t,
                          vcombine_f32(vget_high_f32(tr01.val[1]), vget_high_f32(tr23.val[1])));
            }
            /* Transpose & store heads g0+4..g0+7 */
            {
                float32x4_t r0 = vfmaq_n_f32(base_hi, a0_hi, s0);
                float32x4_t r1 = vfmaq_n_f32(base_hi, a1_hi, s1);
                float32x4_t r2 = vfmaq_n_f32(base_hi, a2_hi, s2);
                float32x4_t r3 = vfmaq_n_f32(base_hi, a3_hi, s3);
                float32x4x2_t tr01 = vtrnq_f32(r0, r1);
                float32x4x2_t tr23 = vtrnq_f32(r2, r3);
                vst1q_f32(scores_out + (size_t)(g0 + 4) * (size_t)T + t,
                          vcombine_f32(vget_low_f32(tr01.val[0]), vget_low_f32(tr23.val[0])));
                vst1q_f32(scores_out + (size_t)(g0 + 5) * (size_t)T + t,
                          vcombine_f32(vget_low_f32(tr01.val[1]), vget_low_f32(tr23.val[1])));
                vst1q_f32(scores_out + (size_t)(g0 + 6) * (size_t)T + t,
                          vcombine_f32(vget_high_f32(tr01.val[0]), vget_high_f32(tr23.val[0])));
                vst1q_f32(scores_out + (size_t)(g0 + 7) * (size_t)T + t,
                          vcombine_f32(vget_high_f32(tr01.val[1]), vget_high_f32(tr23.val[1])));
            }
        }
        for (; t < t_hi; ++t) {
            const uint8_t* ct = codes + (size_t)t * (size_t)n_oct;
            float32x4_t alo = vdupq_n_f32(0.0f), ahi = vdupq_n_f32(0.0f);
            for (int32_t b = 0; b < n_oct; ++b) {
                const float* p = tile + ((size_t)b << 11) + ((uint32_t)ct[b] << 3);
                alo = vaddq_f32(alo, vld1q_f32(p));
                ahi = vaddq_f32(ahi, vld1q_f32(p + 4));
            }
            float st = blk_scales[t / scale_block] * ((float)u8_scales[t] * inv255);
            float tmp[8];
            vst1q_f32(tmp, vfmaq_n_f32(base_lo, alo, st));
            vst1q_f32(tmp + 4, vfmaq_n_f32(base_hi, ahi, st));
            for (int k = 0; k < 8; ++k) {
                scores_out[(size_t)(g0 + k) * (size_t)T + t] = tmp[k];
            }
        }
    }
}
#endif

/*
 * Public C99 Zero-Dequant 1-Shell E8 LUT QK Scorer (supports 1 or 2 worker threads, strictly <= 2!).
 */
void e8_lut_qk_scores_1shell(
    const float* q_rot,           /* [G, d] rotated & equalized queries */
    const float* base_offsets,    /* [G] <q_g, mu_K> */
    const uint8_t* codes,         /* [T, d/8] */
    const uint8_t* u8_scales,     /* [T] */
    const float* blk_scales,      /* [ceil(T / scale_block)] */
    int32_t scale_block,
    int32_t G,
    int32_t T,
    int32_t d,
    int32_t n_threads,
    float* scores_out             /* [G, T] */
) {
    const int32_t n_oct = d >> 3;
    float* lut_g = (float*)malloc((size_t)G * (size_t)(n_oct * 256) * sizeof(float));
    if (!lut_g) return;
    e8_precompute_query_lut(q_rot, G, d, lut_g);

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    /* Keep GQA tile <= 128 KiB (Apple Silicon P-core L1D size): G_TILE=8 for n_oct<=16, G_TILE=4 for n_oct=32 */
    if ((G & 7) == 0 && G >= 8 && n_oct <= 16) {
        int32_t n_tiles8 = G >> 3;
        float* lut_tiles8 = (float*)malloc((size_t)n_tiles8 * (size_t)(n_oct * 256 * 8) * sizeof(float));
        if (lut_tiles8) {
            for (int32_t ti = 0; ti < n_tiles8; ++ti) {
                float* dst_t = lut_tiles8 + (size_t)ti * (size_t)(n_oct * 256 * 8);
                const float* ls[8];
                for (int k = 0; k < 8; ++k) {
                    ls[k] = lut_g + (size_t)(8 * ti + k) * (size_t)(n_oct * 256);
                }
                for (int32_t idx = 0; idx < n_oct * 256; ++idx) {
                    float* row = dst_t + ((size_t)idx << 3);
                    for (int k = 0; k < 8; ++k) {
                        row[k] = ls[k][idx];
                    }
                }
            }
#if defined(__APPLE__)
            int32_t nth = (n_threads >= 2 && T >= 4096) ? 2 : 1;
            if (nth == 2) {
                int32_t mid = ((T >> 1) >> 2) << 2;
                dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
                    int32_t lo = (tid == 0) ? 0 : mid;
                    int32_t hi = (tid == 0) ? mid : T;
                    score_1shell_gqa8_range(
                        lut_tiles8, base_offsets, codes, u8_scales, blk_scales,
                        scale_block, n_tiles8, T, n_oct, lo, hi, scores_out
                    );
                });
            } else
#endif
            {
                score_1shell_gqa8_range(
                    lut_tiles8, base_offsets, codes, u8_scales, blk_scales,
                    scale_block, n_tiles8, T, n_oct, 0, T, scores_out
                );
            }
            free(lut_tiles8);
            free(lut_g);
            return;
        }
    }
#endif

    float* lut_tiles = NULL;
    int32_t n_tiles = G >> 2;
    if (n_tiles > 0) {
        lut_tiles = (float*)malloc((size_t)n_tiles * (size_t)(n_oct * 256 * 4) * sizeof(float));
        if (lut_tiles) {
            for (int32_t ti = 0; ti < n_tiles; ++ti) {
                float* dst_t = lut_tiles + (size_t)ti * (size_t)(n_oct * 256 * 4);
                const float* l0 = lut_g + (size_t)(4 * ti + 0) * (size_t)(n_oct * 256);
                const float* l1 = lut_g + (size_t)(4 * ti + 1) * (size_t)(n_oct * 256);
                const float* l2 = lut_g + (size_t)(4 * ti + 2) * (size_t)(n_oct * 256);
                const float* l3 = lut_g + (size_t)(4 * ti + 3) * (size_t)(n_oct * 256);
                for (int32_t idx = 0; idx < n_oct * 256; ++idx) {
                    dst_t[4 * idx + 0] = l0[idx];
                    dst_t[4 * idx + 1] = l1[idx];
                    dst_t[4 * idx + 2] = l2[idx];
                    dst_t[4 * idx + 3] = l3[idx];
                }
            }
        }
    }

#if defined(__APPLE__)
    int32_t nth = (n_threads >= 2 && T >= 4096) ? 2 : 1;
    if (nth == 2) {
        int32_t mid = ((T >> 1) >> 2) << 2;
        dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            int32_t lo = (tid == 0) ? 0 : mid;
            int32_t hi = (tid == 0) ? mid : T;
            score_1shell_range_impl(
                lut_g, lut_tiles, base_offsets, codes, u8_scales, blk_scales,
                scale_block, G, T, n_oct, lo, hi, scores_out
            );
        });
    } else
#endif
    {
        score_1shell_range_impl(
            lut_g, lut_tiles, base_offsets, codes, u8_scales, blk_scales,
            scale_block, G, T, n_oct, 0, T, scores_out
        );
    }

    free(lut_tiles);
    free(lut_g);
}

static void add_int8_spine_range(
    const float* q_spine_scaled,
    const int8_t* spine_codes_i8,
    int32_t r,
    int32_t G,
    int32_t T,
    int32_t t_lo,
    int32_t t_hi,
    float* scores_out
) {
    for (int32_t g = 0; g < G; ++g) {
        const float* qs = q_spine_scaled + (size_t)g * (size_t)r;
        float* out_g = scores_out + (size_t)g * (size_t)T;
        for (int32_t t = t_lo; t < t_hi; ++t) {
            const int8_t* cs = spine_codes_i8 + (size_t)t * (size_t)r;
            float sp_acc = 0.0f;
            for (int32_t a = 0; a < r; ++a) {
                sp_acc += qs[a] * (float)cs[a];
            }
            out_g[t] += sp_acc;
        }
    }
}

/*
 * Fused Two-Axis (INT8 rank-r Spine + 1-Shell E8 Residual) Zero-Dequant Scorer:
 *   scores_out[g, t] = base_offsets[g] + <q_spine[g, 0..r), c_spine[t, 0..r)> + s_t * sum_b LUT[g, b, code[t, b]].
 */
void e8_lut_qk_scores_two_axis(
    const float* q_rot,           /* [G, d] */
    const float* base_offsets,    /* [G] */
    const float* q_spine_scaled,  /* [G, r] pre-multiplied by basis column scales! */
    const int8_t* spine_codes_i8, /* [T, r] */
    int32_t r,
    const uint8_t* codes,         /* [T, d/8] */
    const uint8_t* u8_scales,     /* [T] */
    const float* blk_scales,      /* [ceil(T / scale_block)] */
    int32_t scale_block,
    int32_t G,
    int32_t T,
    int32_t d,
    int32_t n_threads,
    float* scores_out             /* [G, T] */
) {
    /* First compute 1-Shell E8 LUT + base_offsets into scores_out */
    e8_lut_qk_scores_1shell(
        q_rot, base_offsets, codes, u8_scales, blk_scales,
        scale_block, G, T, d, n_threads, scores_out
    );
    if (r <= 0 || spine_codes_i8 == NULL || q_spine_scaled == NULL) {
        return;
    }

#if defined(__APPLE__)
    int32_t nth = (n_threads >= 2 && T >= 4096) ? 2 : 1;
    if (nth == 2) {
        int32_t mid = T >> 1;
        dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            int32_t lo = (tid == 0) ? 0 : mid;
            int32_t hi = (tid == 0) ? mid : T;
            add_int8_spine_range(q_spine_scaled, spine_codes_i8, r, G, T, lo, hi, scores_out);
        });
        return;
    }
#endif
    add_int8_spine_range(q_spine_scaled, spine_codes_i8, r, G, T, 0, T, scores_out);
}

/*
 * Zero-Dequant 2-Shell E8 LUT Scorer:
 *   scores_out[g, t] = base_offsets[g] + s1_t * sum_b LUT[g, b, c1[t, b]] + s2_t * sum_b LUT[g, b, c2[t, b]].
 */
void e8_lut_qk_scores_2shell(
    const float* q_rot,
    const float* base_offsets,
    const uint8_t* codes1,
    const uint8_t* codes2,
    const uint8_t* u8_scales1,
    const uint8_t* u8_scales2,
    const float* blk_scales1,
    const float* blk_scales2,
    int32_t scale_block,
    int32_t G,
    int32_t T,
    int32_t d,
    int32_t n_threads,
    float* scores_out
) {
    /* Pass 1: base_offsets + shell 1 */
    e8_lut_qk_scores_1shell(
        q_rot, base_offsets, codes1, u8_scales1, blk_scales1,
        scale_block, G, T, d, n_threads, scores_out
    );
    /* Pass 2: shell 2 with zero base offsets, added into scores_out */
    float* zero_base = (float*)calloc((size_t)G, sizeof(float));
    float* s2_buf = (float*)malloc((size_t)G * (size_t)T * sizeof(float));
    if (zero_base && s2_buf) {
        e8_lut_qk_scores_1shell(
            q_rot, zero_base, codes2, u8_scales2, blk_scales2,
            scale_block, G, T, d, n_threads, s2_buf
        );
        size_t tot = (size_t)G * (size_t)T;
        for (size_t i = 0; i < tot; ++i) {
            scores_out[i] += s2_buf[i];
        }
    }
    free(zero_base);
    free(s2_buf);
}

/*
 * Dual Zero-Dequant Value Histogram Aggregation for 1-Shell E8:
 * Computes out_rot[G, d] = sum_{t=0..T-1} probs[G, t] * (s_t * root(v_codes[t, 0..n_oct)))
 * via L1-cache-resident histogram hist[n_oct, 256] (8x fewer ops than dense P @ V!).
 */
void e8_lut_pv_agg_1shell(
    const float* probs,           /* [G, T] normalized attention weights */
    const uint8_t* v_codes,       /* [T, d/8] */
    const uint8_t* v_u8_scales,   /* [T] */
    const float* v_blk_scales,    /* [ceil(T / scale_block)] */
    int32_t scale_block,
    int32_t G,
    int32_t T,
    int32_t d,
    float* out_rot                /* [G, d] rotated value combination (caller applies U_V^T + mu_V) */
) {
    float table[256 * 8];
    e8_build_codebook_256x8(table);
    const int32_t n_oct = d >> 3;
    const float inv255 = 1.0f / 255.0f;

    float* v_scales_f = (float*)malloc((size_t)T * sizeof(float));
    float* hist = (float*)malloc((size_t)(n_oct * 256) * sizeof(float));
    if (!v_scales_f || !hist) {
        free(v_scales_f);
        free(hist);
        return;
    }

    for (int32_t t = 0; t < T; ++t) {
        v_scales_f[t] = v_blk_scales[t / scale_block] * ((float)v_u8_scales[t] * inv255);
    }

    for (int32_t g = 0; g < G; ++g) {
        memset(hist, 0, (size_t)(n_oct * 256) * sizeof(float));
        const float* pg = probs + (size_t)g * (size_t)T;
        for (int32_t t = 0; t < T; ++t) {
            float alpha = pg[t] * v_scales_f[t];
            const uint8_t* vc = v_codes + (size_t)t * (size_t)n_oct;
            for (int32_t b = 0; b < n_oct; ++b) {
                hist[((size_t)b << 8) + vc[b]] += alpha;
            }
        }
        /* Contract [n_oct, 120] antipodal folded weights against 120 half-roots in O(d)! */
        float* og = out_rot + (size_t)g * (size_t)d;
        memset(og, 0, (size_t)d * sizeof(float));
        for (int32_t b = 0; b < n_oct; ++b) {
            const float* hb = hist + ((size_t)b << 8);
            float* ob = og + (b << 3);
            for (int32_t h = 0; h < 120; ++h) {
                float net_w = hb[h] - hb[120 + h];
                const float* rh = table + (h << 3);
                for (int k = 0; k < 8; ++k) {
                    ob[k] += net_w * rh[k];
                }
            }
        }
    }

    free(v_scales_f);
    free(hist);
}

/*
 * Honest Native ARM64 NEON Dense FP16 KV Baseline (`Q_f32 [G, d] @ K_fp16 [T, d]^T -> scores [G, T]`).
 * Reads IEEE-754 FP16 keys directly in registers via `vld1_f16` + `vcvt_f32_f16` (zero intermediate buffer!),
 * using identical 1- or 2-thread cap for fair apples-to-apples comparison.
 */
static void dense_fp16_range_impl(
    const float* q_f32,
    const uint16_t* k_fp16,
    int32_t G,
    int32_t T,
    int32_t d,
    int32_t t_lo,
    int32_t t_hi,
    float* scores_out
) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (int32_t t = t_lo; t < t_hi; ++t) {
        const __fp16* kt = (const __fp16*)(k_fp16 + (size_t)t * (size_t)d);
        for (int32_t g = 0; g < G; ++g) {
            const float* qg = q_f32 + (size_t)g * (size_t)d;
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (int32_t c = 0; c < d; c += 8) {
                float16x8_t kh = vld1q_f16(kt + c);
                float32x4_t kf0 = vcvt_f32_f16(vget_low_f16(kh));
                float32x4_t kf1 = vcvt_f32_f16(vget_high_f16(kh));
                acc0 = vfmaq_f32(acc0, vld1q_f32(qg + c), kf0);
                acc1 = vfmaq_f32(acc1, vld1q_f32(qg + c + 4), kf1);
            }
            scores_out[(size_t)g * (size_t)T + (size_t)t] = vaddvq_f32(vaddq_f32(acc0, acc1));
        }
    }
#else
    for (int32_t t = t_lo; t < t_hi; ++t) {
        (void)q_f32; (void)k_fp16; (void)G; (void)T; (void)d; (void)scores_out;
    }
#endif
}

void dense_fp16_qk_scores_neon(
    const float* q_f32,       /* [G, d] */
    const uint16_t* k_fp16,   /* [T, d] IEEE FP16 bits */
    int32_t G,
    int32_t T,
    int32_t d,
    int32_t n_threads,
    float* scores_out         /* [G, T] */
) {
#if defined(__APPLE__)
    int32_t nth = (n_threads >= 2 && T >= 4096) ? 2 : 1;
    if (nth == 2) {
        int32_t mid = T >> 1;
        dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            int32_t lo = (tid == 0) ? 0 : mid;
            int32_t hi = (tid == 0) ? mid : T;
            dense_fp16_range_impl(q_f32, k_fp16, G, T, d, lo, hi, scores_out);
        });
        return;
    }
#endif
    dense_fp16_range_impl(q_f32, k_fp16, G, T, d, 0, T, scores_out);
}

/*
 * Apple Accelerate AMX `cblas_sgemm` FP32 Dense Ceiling Baseline (`Q_f32 [G, d] @ K_f32 [T, d]^T`).
 */
void dense_fp32_qk_scores_cblas(
    const float* q_f32,       /* [G, d] */
    const float* k_f32,       /* [T, d] */
    int32_t G,
    int32_t T,
    int32_t d,
    float* scores_out         /* [G, T] */
) {
#if defined(__APPLE__)
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        G,
        T,
        d,
        1.0f,
        q_f32,
        d,
        k_f32,
        d,
        0.0f,
        scores_out,
        T
    );
#else
    for (int32_t g = 0; g < G; ++g) {
        for (int32_t t = 0; t < T; ++t) {
            float acc = 0.0f;
            for (int32_t c = 0; c < d; ++c) {
                acc += q_f32[g * d + c] * k_f32[t * d + c];
            }
            scores_out[g * T + t] = acc;
        }
    }
#endif
}
