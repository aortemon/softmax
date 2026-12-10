#include "softmax.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#ifdef SOFTMAX_USE_CUDA
#include <cuda_runtime.h>
#endif

#ifndef SOFTMAX_TEST_DATA_DIR
#define SOFTMAX_TEST_DATA_DIR "tests/data"
#endif

namespace {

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

std::vector<std::pair<int, int>> discover_cases(const std::filesystem::path& dir) {
    std::vector<std::pair<int, int>> cases;
    if (!std::filesystem::exists(dir)) {
        return cases;
    }
    const std::regex pattern(R"(^X_(\d+)_(\d+)\.bin$)");
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        std::smatch match;
        if (std::regex_match(name, match, pattern)) {
            cases.emplace_back(std::stoi(match[1].str()), std::stoi(match[2].str()));
        }
    }
    std::sort(cases.begin(), cases.end());
    cases.erase(std::unique(cases.begin(), cases.end()), cases.end());
    return cases;
}

bool read_bin(const std::filesystem::path& path, std::vector<float>& data,
              std::size_t expected_elems) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    const std::streamoff bytes = in.tellg();
    if (bytes < 0 || static_cast<std::size_t>(bytes) != expected_elems * sizeof(float)) {
        return false;
    }
    data.resize(expected_elems);
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(data.data()), bytes);
    return in.good();
}

void compute_errors(const std::vector<float>& y, const std::vector<float>& ref,
                    double& max_abs, double& max_rel, std::size_t& nonfinite) {
    max_abs = 0.0;
    max_rel = 0.0;
    nonfinite = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(y[i])) {
            ++nonfinite;
        }
        const double d = std::fabs(static_cast<double>(y[i]) - static_cast<double>(ref[i]));
        const double denom = std::max(std::fabs(static_cast<double>(ref[i])), 1e-6);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / denom);
    }
}

}  // namespace

TEST(SoftmaxFunctional, MatchesNumpyReference) {
#ifdef SOFTMAX_USE_CUDA
    register_cuda_impl();
#endif
    const std::filesystem::path data_dir(SOFTMAX_TEST_DATA_DIR);
    const auto cases = discover_cases(data_dir);
    ASSERT_FALSE(cases.empty())
        << "No tests/data/X_<M>_<N>.bin found. Run: python3 scripts/make_ref.py";

    const auto impls = get_softmax_impls();
    ASSERT_FALSE(impls.empty());

    for (const auto& [M, N] : cases) {
        const std::size_t elems = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
        std::vector<float> x;
        std::vector<float> ref;
        ASSERT_TRUE(read_bin(data_dir / ("X_" + std::to_string(M) + "_" + std::to_string(N) + ".bin"),
                             x, elems))
            << "Cannot read input for M=" << M << " N=" << N;
        ASSERT_TRUE(read_bin(data_dir / ("Y_" + std::to_string(M) + "_" + std::to_string(N) + ".bin"),
                             ref, elems))
            << "Cannot read reference for M=" << M << " N=" << N;

        for (const auto& impl : impls) {
            if (impl.name == "cuda" && !cuda_available()) {
                continue;
            }
            SCOPED_TRACE("impl=" + impl.name + " M=" + std::to_string(M) +
                         " N=" + std::to_string(N));

            std::vector<float> y(elems, 0.0f);
            impl.fn(x.data(), y.data(), M, N);

            double max_abs = 0.0;
            double max_rel = 0.0;
            std::size_t nonfinite = 0;
            compute_errors(y, ref, max_abs, max_rel, nonfinite);

            const double abs_threshold = (N <= 1024) ? 1e-4 : 1e-3;
            EXPECT_EQ(nonfinite, 0u);
            EXPECT_LT(max_abs, abs_threshold)
                << "max_abs_err=" << max_abs << " (threshold " << abs_threshold << ")";
            EXPECT_LT(max_rel, 1e-3) << "max_rel_err=" << max_rel;
            std::cout << "M=" << M << " N=" << N << " impl=" << impl.name
                      << " max_abs_err=" << max_abs << " max_rel_err=" << max_rel << "\n";
        }
    }
}
