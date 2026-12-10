#include "softmax.hpp"
#include "softmax_cpu_impls.hpp"

#include <cmath>
#include <limits>
#include <mutex>
#include <vector>

namespace {

std::vector<SoftmaxImpl>& registry() {
    static std::vector<SoftmaxImpl> impls = {
        {"naive", &softmax_naive, true},
        {"omp", &softmax_omp, false},
        {"omp_vec", &softmax_omp_vec, false},
    };
    return impls;
}

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}

}  // namespace

void register_softmax_impl(const SoftmaxImpl& impl) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto& impls = registry();
    for (const auto& existing : impls) {
        if (existing.name == impl.name) {
            return; 
        }
    }
    impls.push_back(impl);
}

std::vector<SoftmaxImpl> get_softmax_impls() {
    std::lock_guard<std::mutex> lock(registry_mutex());
    return registry();
}

void softmax_naive(const float* x, float* y, int M, int N) {
    if (M <= 0 || N <= 0) {
        return;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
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
