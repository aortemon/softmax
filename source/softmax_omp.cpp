#include "softmax_cpu_impls.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

void softmax_omp(const float* x, float* y, int M, int N) {
    if (M <= 0 || N <= 0) {
        return;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();

#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const float* row = x + static_cast<std::size_t>(i) * N;
        float* out = y + static_cast<std::size_t>(i) * N;

        float row_max = neg_inf;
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
}
