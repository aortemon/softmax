#include "softmax.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef SOFTMAX_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

constexpr int kSizes[] = {256, 1024, 2048};
constexpr int kWarmup = 2;
constexpr int kIters = 5;

bool cuda_available() {
#ifdef SOFTMAX_USE_CUDA
    static int cached = -1;
    if (cached < 0) {
        int count = 0;
        cached = (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) ? 1 : 0;
    }
    return cached == 1;
#else
    return false;
#endif
}

double measure_ms(const SoftmaxImpl& impl, const float* x, float* y, int M, int N) {
    std::vector<double> samples;
    samples.reserve(kIters);
    for (int i = 0; i < kWarmup; ++i) {
        impl.fn(x, y, M, N);
    }
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        impl.fn(x, y, M, N);
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

}  // namespace

TEST(SoftmaxPerformance, ThroughputSmoke) {
#ifdef SOFTMAX_USE_CUDA
    register_cuda_impl();
#endif
    const auto impls = get_softmax_impls();
    ASSERT_FALSE(impls.empty());

    const auto ref_it = std::find_if(impls.begin(), impls.end(),
                                     [](const SoftmaxImpl& impl) { return impl.is_reference; });
    ASSERT_NE(ref_it, impls.end());
    const SoftmaxImpl reference = *ref_it;

    std::mt19937 gen(2024u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (int N : kSizes) {
        const int M = N;
        const std::size_t elems = static_cast<std::size_t>(M) * N;
        std::vector<float> x(elems);
        for (float& v : x) {
            v = dist(gen);
        }
        std::vector<float> ref(elems);
        std::vector<float> y(elems);
        reference.fn(x.data(), ref.data(), M, N);

        for (const auto& impl : impls) {
            if (impl.name == "cuda" && !cuda_available()) {
                continue;
            }
            SCOPED_TRACE("impl=" + impl.name + " M=" + std::to_string(M) +
                         " N=" + std::to_string(N));
            const double ms = measure_ms(impl, x.data(), y.data(), M, N);

            double max_abs = 0.0;
            std::size_t nonfinite = 0;
            for (std::size_t i = 0; i < elems; ++i) {
                if (!std::isfinite(y[i])) {
                    ++nonfinite;
                }
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(y[i]) - ref[i]));
            }
            const double gflops = 5.0 * elems / (ms * 1e6);
            const double gbs = 8.0 * elems / (ms * 1e6);
            std::cout << "M=" << M << " N=" << N << " impl=" << impl.name
                      << " time_ms=" << ms << " GFLOPS=" << gflops << " GB/s=" << gbs
                      << " max_abs_err=" << max_abs << "\n";

            EXPECT_GT(ms, 0.0);
            EXPECT_GT(gflops, 0.0);
            EXPECT_EQ(nonfinite, 0u);
            EXPECT_LT(max_abs, 1e-3);
        }
    }
}
