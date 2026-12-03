// Fast AVX-512 + OpenMP C accelerator (with portable scalar fallback) for HTR-XDNA SO4-3.00:
//   1. SoA Viterbi batch search (L=11, K=8, V=4, T<=64, QTIP tail-biting seam)
//   2. Zero-copy in-place 16-col Block-LDLQ feedback update: F[:, :k_end] += Ek @ Lb_sl
//   3. Blocked OpenMP triangular Cholesky solve for GPTAQ shift
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
static void viterbi_so4_L11_impl(
    const float* __restrict__ x,      // [T, 4]
    const float* __restrict__ w,      // [T, 4]
    const float* __restrict__ cb0,    // [2048] aligned 64
    const float* __restrict__ cb1,
    const float* __restrict__ cb2,
    const float* __restrict__ cb3,
    int T, int seam_qtip,
    int32_t* __restrict__ out_states)
{
    float cost_a[2048] __attribute__((aligned(64)));
    float cost_b[2048] __attribute__((aligned(64)));
    uint16_t bps[64 * 8] __attribute__((aligned(64)));

    for (int pass = 0; pass < 2; ++pass) {
        int roll = (pass == 0 && seam_qtip) ? (T / 2) : 0;
        int j0 = -1;
        if (pass == 1) {
            int best_s = 0;
            float best_c = FLT_MAX;
            for (int s = 0; s < 2048; ++s) {
                if (cost_a[s] < best_c) { best_c = cost_a[s]; best_s = s; }
            }
            if (seam_qtip) {
                int s = best_s, h = T / 2;
                for (int t = T - 1; t > h; --t) {
                    int low = s >> 8;
                    int top = bps[(t - 1) * 8 + low];
                    s = (top << 3) | low;
                }
                j0 = s >> 8;
            } else {
                j0 = best_s & 7;
            }
        }

        int t0 = (0 - roll + T) % T;
        __m512 vx0 = _mm512_set1_ps(x[t0*4 + 0]), vx1 = _mm512_set1_ps(x[t0*4 + 1]);
        __m512 vx2 = _mm512_set1_ps(x[t0*4 + 2]), vx3 = _mm512_set1_ps(x[t0*4 + 3]);
        __m512 vw0 = _mm512_set1_ps(w[t0*4 + 0]), vw1 = _mm512_set1_ps(w[t0*4 + 1]);
        __m512 vw2 = _mm512_set1_ps(w[t0*4 + 2]), vw3 = _mm512_set1_ps(w[t0*4 + 3]);
        if (j0 < 0) {
            for (int s = 0; s < 2048; s += 16) {
                __m512 d0 = _mm512_sub_ps(vx0, _mm512_load_ps(cb0 + s));
                __m512 d1 = _mm512_sub_ps(vx1, _mm512_load_ps(cb1 + s));
                __m512 d2 = _mm512_sub_ps(vx2, _mm512_load_ps(cb2 + s));
                __m512 d3 = _mm512_sub_ps(vx3, _mm512_load_ps(cb3 + s));
                __m512 dist = _mm512_fmadd_ps(vw0, _mm512_mul_ps(d0, d0),
                              _mm512_fmadd_ps(vw1, _mm512_mul_ps(d1, d1),
                              _mm512_fmadd_ps(vw2, _mm512_mul_ps(d2, d2),
                                              _mm512_mul_ps(vw3, _mm512_mul_ps(d3, d3)))));
                _mm512_store_ps(cost_a + s, dist);
            }
        } else {
            __m512 vinf = _mm512_set1_ps(1e30f);
            for (int s = 0; s < 2048; s += 16) _mm512_store_ps(cost_a + s, vinf);
            int s0 = j0 << 8;
            for (int s = s0; s < s0 + 256; s += 16) {
                __m512 d0 = _mm512_sub_ps(vx0, _mm512_load_ps(cb0 + s));
                __m512 d1 = _mm512_sub_ps(vx1, _mm512_load_ps(cb1 + s));
                __m512 d2 = _mm512_sub_ps(vx2, _mm512_load_ps(cb2 + s));
                __m512 d3 = _mm512_sub_ps(vx3, _mm512_load_ps(cb3 + s));
                __m512 dist = _mm512_fmadd_ps(vw0, _mm512_mul_ps(d0, d0),
                              _mm512_fmadd_ps(vw1, _mm512_mul_ps(d1, d1),
                              _mm512_fmadd_ps(vw2, _mm512_mul_ps(d2, d2),
                                              _mm512_mul_ps(vw3, _mm512_mul_ps(d3, d3)))));
                _mm512_store_ps(cost_a + s, dist);
            }
        }

        for (int t = 1; t < T; ++t) {
            __m256 vmin = _mm256_load_ps(cost_a);
            __m256i varg = _mm256_setzero_si256();
            for (int top = 1; top < 256; ++top) {
                __m256 vc = _mm256_load_ps(cost_a + top * 8);
                __m256 cmp = _mm256_cmp_ps(vc, vmin, _CMP_LT_OQ);
                vmin = _mm256_blendv_ps(vmin, vc, cmp);
                varg = _mm256_blendv_epi8(varg, _mm256_set1_epi32(top), _mm256_castps_si256(cmp));
            }
            float min_low[8] __attribute__((aligned(32)));
            int32_t arg_low[8] __attribute__((aligned(32)));
            _mm256_store_ps(min_low, vmin);
            _mm256_store_si256((__m256i*)arg_low, varg);
            uint16_t* bp_row = bps + (t - 1) * 8;
            for (int low = 0; low < 8; ++low) bp_row[low] = (uint16_t)arg_low[low];

            int tr = (t - roll + T) % T;
            vx0 = _mm512_set1_ps(x[tr*4 + 0]); vx1 = _mm512_set1_ps(x[tr*4 + 1]);
            vx2 = _mm512_set1_ps(x[tr*4 + 2]); vx3 = _mm512_set1_ps(x[tr*4 + 3]);
            vw0 = _mm512_set1_ps(w[tr*4 + 0]); vw1 = _mm512_set1_ps(w[tr*4 + 1]);
            vw2 = _mm512_set1_ps(w[tr*4 + 2]); vw3 = _mm512_set1_ps(w[tr*4 + 3]);

            for (int low = 0; low < 8; ++low) {
                __m512 vbase = _mm512_set1_ps(min_low[low]);
                int s0 = low << 8;
                for (int s = s0; s < s0 + 256; s += 16) {
                    __m512 d0 = _mm512_sub_ps(vx0, _mm512_load_ps(cb0 + s));
                    __m512 d1 = _mm512_sub_ps(vx1, _mm512_load_ps(cb1 + s));
                    __m512 d2 = _mm512_sub_ps(vx2, _mm512_load_ps(cb2 + s));
                    __m512 d3 = _mm512_sub_ps(vx3, _mm512_load_ps(cb3 + s));
                    __m512 dist = _mm512_fmadd_ps(vw0, _mm512_mul_ps(d0, d0),
                                  _mm512_fmadd_ps(vw1, _mm512_mul_ps(d1, d1),
                                  _mm512_fmadd_ps(vw2, _mm512_mul_ps(d2, d2),
                                  _mm512_fmadd_ps(vw3, _mm512_mul_ps(d3, d3), vbase))));
                    _mm512_store_ps(cost_b + s, dist);
                }
            }
            memcpy(cost_a, cost_b, 2048 * sizeof(float));
        }

        if (pass == 1) {
            int best_s = j0;
            float best_c = 1e30f;
            for (int top = 0; top < 256; ++top) {
                int s = (top << 3) | j0;
                if (cost_a[s] < best_c) { best_c = cost_a[s]; best_s = s; }
            }
            int s = best_s;
            out_states[T - 1] = s;
            for (int t = T - 1; t > 0; --t) {
                int low = s >> 8;
                int top = bps[(t - 1) * 8 + low];
                s = (top << 3) | low;
                out_states[t - 1] = s;
            }
        }
    }
}
#else
static void viterbi_so4_L11_impl(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ cb0,
    const float* __restrict__ cb1,
    const float* __restrict__ cb2,
    const float* __restrict__ cb3,
    int T, int seam_qtip,
    int32_t* __restrict__ out_states)
{
    float cost_a[2048];
    float cost_b[2048];
    uint16_t bps[64 * 8];

    for (int pass = 0; pass < 2; ++pass) {
        int roll = (pass == 0 && seam_qtip) ? (T / 2) : 0;
        int j0 = -1;
        if (pass == 1) {
            int best_s = 0;
            float best_c = FLT_MAX;
            for (int s = 0; s < 2048; ++s) {
                if (cost_a[s] < best_c) { best_c = cost_a[s]; best_s = s; }
            }
            if (seam_qtip) {
                int s = best_s, h = T / 2;
                for (int t = T - 1; t > h; --t) {
                    int low = s >> 8;
                    int top = bps[(t - 1) * 8 + low];
                    s = (top << 3) | low;
                }
                j0 = s >> 8;
            } else {
                j0 = best_s & 7;
            }
        }

        int t0 = (0 - roll + T) % T;
        float x0 = x[t0*4 + 0], x1 = x[t0*4 + 1], x2 = x[t0*4 + 2], x3 = x[t0*4 + 3];
        float w0 = w[t0*4 + 0], w1 = w[t0*4 + 1], w2 = w[t0*4 + 2], w3 = w[t0*4 + 3];
        if (j0 < 0) {
            for (int s = 0; s < 2048; ++s) {
                float d0 = x0 - cb0[s], d1 = x1 - cb1[s], d2 = x2 - cb2[s], d3 = x3 - cb3[s];
                cost_a[s] = w0*d0*d0 + w1*d1*d1 + w2*d2*d2 + w3*d3*d3;
            }
        } else {
            for (int s = 0; s < 2048; ++s) cost_a[s] = 1e30f;
            int s0 = j0 << 8;
            for (int s = s0; s < s0 + 256; ++s) {
                float d0 = x0 - cb0[s], d1 = x1 - cb1[s], d2 = x2 - cb2[s], d3 = x3 - cb3[s];
                cost_a[s] = w0*d0*d0 + w1*d1*d1 + w2*d2*d2 + w3*d3*d3;
            }
        }

        for (int t = 1; t < T; ++t) {
            float min_low[8];
            uint16_t* bp_row = bps + (t - 1) * 8;
            for (int low = 0; low < 8; ++low) {
                float best = cost_a[low];
                uint16_t arg = 0;
                for (int top = 1; top < 256; ++top) {
                    float c = cost_a[top * 8 + low];
                    if (c < best) { best = c; arg = (uint16_t)top; }
                }
                min_low[low] = best;
                bp_row[low] = arg;
            }
            int tr = (t - roll + T) % T;
            x0 = x[tr*4 + 0]; x1 = x[tr*4 + 1]; x2 = x[tr*4 + 2]; x3 = x[tr*4 + 3];
            w0 = w[tr*4 + 0]; w1 = w[tr*4 + 1]; w2 = w[tr*4 + 2]; w3 = w[tr*4 + 3];
            for (int low = 0; low < 8; ++low) {
                float base = min_low[low];
                int s0 = low << 8;
                for (int s = s0; s < s0 + 256; ++s) {
                    float d0 = x0 - cb0[s], d1 = x1 - cb1[s], d2 = x2 - cb2[s], d3 = x3 - cb3[s];
                    cost_b[s] = base + w0*d0*d0 + w1*d1*d1 + w2*d2*d2 + w3*d3*d3;
                }
            }
            memcpy(cost_a, cost_b, 2048 * sizeof(float));
        }

        if (pass == 1) {
            int best_s = j0;
            float best_c = 1e30f;
            for (int top = 0; top < 256; ++top) {
                int s = (top << 3) | j0;
                if (cost_a[s] < best_c) { best_c = cost_a[s]; best_s = s; }
            }
            int s = best_s;
            out_states[T - 1] = s;
            for (int t = T - 1; t > 0; --t) {
                int low = s >> 8;
                int top = bps[(t - 1) * 8 + low];
                s = (top << 3) | low;
                out_states[t - 1] = s;
            }
        }
    }
}
#endif

void viterbi_batch(
    const float* x,      // [B, T, V]
    const float* w,      // [B, T, V]
    const float* cb,     // [S, V]
    int B, int T, int V, int L, int K,
    int seam_qtip,
    int32_t* out_states) // [B, T]
{
    if (V == 4 && L == 11 && K == 8 && T <= 64) {
        float cb0[2048] __attribute__((aligned(64)));
        float cb1[2048] __attribute__((aligned(64)));
        float cb2[2048] __attribute__((aligned(64)));
        float cb3[2048] __attribute__((aligned(64)));
        for (int s = 0; s < 2048; ++s) {
            cb0[s] = cb[s*4 + 0]; cb1[s] = cb[s*4 + 1];
            cb2[s] = cb[s*4 + 2]; cb3[s] = cb[s*4 + 3];
        }
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int b = 0; b < B; ++b) {
            viterbi_so4_L11_impl(x + (size_t)b * T * 4, w + (size_t)b * T * 4,
                                 cb0, cb1, cb2, cb3, T, seam_qtip, out_states + (size_t)b * T);
        }
    }
}

void ldlq_fb_update_16(
    float* __restrict__ F,
    const float* __restrict__ Ek,      // [N, 16]
    const float* __restrict__ Lb_sl,   // [16, K]
    int N, int K, int k_end)
{
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int n = 0; n < N; ++n) {
        float* fn = F + (size_t)n * K;
        const float* en = Ek + (size_t)n * 16;
#if defined(__AVX512F__)
        __m512 e0  = _mm512_set1_ps(en[0]),  e1  = _mm512_set1_ps(en[1]);
        __m512 e2  = _mm512_set1_ps(en[2]),  e3  = _mm512_set1_ps(en[3]);
        __m512 e4  = _mm512_set1_ps(en[4]),  e5  = _mm512_set1_ps(en[5]);
        __m512 e6  = _mm512_set1_ps(en[6]),  e7  = _mm512_set1_ps(en[7]);
        __m512 e8  = _mm512_set1_ps(en[8]),  e9  = _mm512_set1_ps(en[9]);
        __m512 e10 = _mm512_set1_ps(en[10]), e11 = _mm512_set1_ps(en[11]);
        __m512 e12 = _mm512_set1_ps(en[12]), e13 = _mm512_set1_ps(en[13]);
        __m512 e14 = _mm512_set1_ps(en[14]), e15 = _mm512_set1_ps(en[15]);
        const float* l0  = Lb_sl + (size_t)0  * K; const float* l1  = Lb_sl + (size_t)1  * K;
        const float* l2  = Lb_sl + (size_t)2  * K; const float* l3  = Lb_sl + (size_t)3  * K;
        const float* l4  = Lb_sl + (size_t)4  * K; const float* l5  = Lb_sl + (size_t)5  * K;
        const float* l6  = Lb_sl + (size_t)6  * K; const float* l7  = Lb_sl + (size_t)7  * K;
        const float* l8  = Lb_sl + (size_t)8  * K; const float* l9  = Lb_sl + (size_t)9  * K;
        const float* l10 = Lb_sl + (size_t)10 * K; const float* l11 = Lb_sl + (size_t)11 * K;
        const float* l12 = Lb_sl + (size_t)12 * K; const float* l13 = Lb_sl + (size_t)13 * K;
        const float* l14 = Lb_sl + (size_t)14 * K; const float* l15 = Lb_sl + (size_t)15 * K;
        for (int c = 0; c < k_end; c += 16) {
            __m512 acc = _mm512_loadu_ps(fn + c);
            acc = _mm512_fmadd_ps(e0,  _mm512_loadu_ps(l0  + c), acc);
            acc = _mm512_fmadd_ps(e1,  _mm512_loadu_ps(l1  + c), acc);
            acc = _mm512_fmadd_ps(e2,  _mm512_loadu_ps(l2  + c), acc);
            acc = _mm512_fmadd_ps(e3,  _mm512_loadu_ps(l3  + c), acc);
            acc = _mm512_fmadd_ps(e4,  _mm512_loadu_ps(l4  + c), acc);
            acc = _mm512_fmadd_ps(e5,  _mm512_loadu_ps(l5  + c), acc);
            acc = _mm512_fmadd_ps(e6,  _mm512_loadu_ps(l6  + c), acc);
            acc = _mm512_fmadd_ps(e7,  _mm512_loadu_ps(l7  + c), acc);
            acc = _mm512_fmadd_ps(e8,  _mm512_loadu_ps(l8  + c), acc);
            acc = _mm512_fmadd_ps(e9,  _mm512_loadu_ps(l9  + c), acc);
            acc = _mm512_fmadd_ps(e10, _mm512_loadu_ps(l10 + c), acc);
            acc = _mm512_fmadd_ps(e11, _mm512_loadu_ps(l11 + c), acc);
            acc = _mm512_fmadd_ps(e12, _mm512_loadu_ps(l12 + c), acc);
            acc = _mm512_fmadd_ps(e13, _mm512_loadu_ps(l13 + c), acc);
            acc = _mm512_fmadd_ps(e14, _mm512_loadu_ps(l14 + c), acc);
            acc = _mm512_fmadd_ps(e15, _mm512_loadu_ps(l15 + c), acc);
            _mm512_storeu_ps(fn + c, acc);
        }
#else
        for (int c = 0; c < k_end; ++c) {
            float acc = fn[c];
            for (int j = 0; j < 16; ++j) acc += en[j] * Lb_sl[(size_t)j * K + c];
            fn[c] = acc;
        }
#endif
    }
}

void chol_solve_rows_f32(
    const float* __restrict__ L, // [K, K] lower-triangular
    float* __restrict__ B,       // [N, K] in-place -> overwritten with B @ (L @ L^T)^(-1)
    int N, int K)
{
    float* LT = (float*)malloc((size_t)K * K * sizeof(float));
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int i = 0; i < K; ++i)
        for (int j = 0; j <= i; ++j)
            LT[(size_t)j * K + i] = L[(size_t)i * K + j];

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int n = 0; n < N; ++n) {
        float* row = B + (size_t)n * K;
        for (int i = 0; i < K; ++i) {
            const float* Li = L + (size_t)i * K;
            float sum = 0.0f;
            int j = 0;
#if defined(__AVX512F__)
            __m512 vacc = _mm512_setzero_ps();
            for (; j + 16 <= i; j += 16)
                vacc = _mm512_fmadd_ps(_mm512_loadu_ps(Li + j), _mm512_loadu_ps(row + j), vacc);
            sum = _mm512_reduce_add_ps(vacc);
#endif
            for (; j < i; ++j) sum += Li[j] * row[j];
            row[i] = (row[i] - sum) / Li[i];
        }
        for (int i = K - 1; i >= 0; --i) {
            const float* LTi = LT + (size_t)i * K;
            float sum = 0.0f;
            int j = i + 1;
#if defined(__AVX512F__)
            __m512 vacc = _mm512_setzero_ps();
            for (; j + 16 <= K; j += 16)
                vacc = _mm512_fmadd_ps(_mm512_loadu_ps(LTi + j), _mm512_loadu_ps(row + j), vacc);
            sum = _mm512_reduce_add_ps(vacc);
#endif
            for (; j < K; ++j) sum += LTi[j] * row[j];
            row[i] = (row[i] - sum) / L[(size_t)i * K + i];
        }
    }
    free(LT);
}
