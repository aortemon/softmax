#include "softmax_cpu_impls.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define SOFTMAX_HAVE_AVX2 1
#else
#define SOFTMAX_HAVE_AVX2 0
#endif

namespace {

#if SOFTMAX_HAVE_AVX2

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kExpMin = -87.33654475f; 

inline float horizontal_max(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

inline float horizontal_sum(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

inline __m256 exp_ps(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(kExpMin));

    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(kLog2e)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(kLn2), x);

    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i ni = _mm256_cvtps_epi32(n);
    ni = _mm256_max_epi32(ni, _mm256_set1_epi32(-126));
    const __m256 scale = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, scale);
}

inline void softmax_row_avx2(const float* row, float* out, int N) {
    int j = 0;

    __m256 vmax = _mm256_set1_ps(-INFINITY);
    for (; j + 8 <= N; j += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + j));
    }
    float row_max = horizontal_max(vmax);
    for (int k = j; k < N; ++k) {
        row_max = std::max(row_max, row[k]);
    }

    const __m256 vmax_b = _mm256_set1_ps(row_max);
    __m256 vsum = _mm256_setzero_ps();
    j = 0;
    for (; j + 8 <= N; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(row + j), vmax_b);
        vsum = _mm256_add_ps(vsum, exp_ps(d));
    }
    float sum = horizontal_sum(vsum);
    for (int k = j; k < N; ++k) {
        sum += std::exp(row[k] - row_max);
    }

    const __m256 vinv = _mm256_set1_ps(1.0f / sum);
    j = 0;
    for (; j + 8 <= N; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(row + j), vmax_b);
        _mm256_storeu_ps(out + j, _mm256_mul_ps(exp_ps(d), vinv));
    }
    for (int k = j; k < N; ++k) {
        out[k] = std::exp(row[k] - row_max) / sum;
    }
}

#else

void softmax_row_scalar(const float* row, float* out, int N) {
    float row_max = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < N; ++j) {
        row_max = std::max(row_max, row[j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        const float e = std::exp(row[j] - row_max);
        out[j] = e;
        sum += e;
    }
    const float inv_sum = 1.0f / sum;
    for (int j = 0; j < N; ++j) {
        out[j] *= inv_sum;
    }
}

#endif

}  // namespace

void softmax_omp_vec(const float* x, float* y, int M, int N) {
    if (M <= 0 || N <= 0) {
        return;
    }

#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const float* row = x + static_cast<std::size_t>(i) * N;
        float* out = y + static_cast<std::size_t>(i) * N;
#if SOFTMAX_HAVE_AVX2
        softmax_row_avx2(row, out, N);
#else
        softmax_row_scalar(row, out, N);
#endif
    }
}
