#include "softmax.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#else
inline int omp_get_max_threads() { return 1; }
inline void omp_set_num_threads(int) {}
#endif

#ifdef SOFTMAX_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

constexpr int kWarmup = 3;
constexpr int kIters = 10;

struct ScalingCase {
    int M;
    int N;
};

constexpr ScalingCase kScalingCases[] = {
    {256, 256},     
    {1024, 1024},  
    {4096, 2048},   
};

double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    double result = values[mid];
    if (values.size() % 2 == 0) {
        std::nth_element(values.begin(), values.begin() + mid - 1, values.end());
        result = 0.5 * (result + values[mid - 1]);
    }
    return result;
}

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

double time_impl(const SoftmaxImpl& impl, const float* x, float* y, int M, int N) {
    std::vector<double> samples;
    samples.reserve(kIters);

#ifdef SOFTMAX_USE_CUDA
    if (impl.name == "cuda") {
        for (int i = 0; i < kWarmup; ++i) {
            impl.fn(x, y, M, N);
        }
        cudaEvent_t start;
        cudaEvent_t stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        for (int i = 0; i < kIters; ++i) {
            cudaEventRecord(start);
            impl.fn(x, y, M, N);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, start, stop);
            samples.push_back(static_cast<double>(ms));
        }
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return median(samples);
    }
#endif

    for (int i = 0; i < kWarmup; ++i) {
        impl.fn(x, y, M, N);
    }
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        impl.fn(x, y, M, N);
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return median(samples);
}

void compute_errors(const float* y, const float* ref, std::size_t n,
                    double& max_abs, double& max_rel) {
    max_abs = 0.0;
    max_rel = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(y[i]) - static_cast<double>(ref[i]));
        const double denom = std::max(std::fabs(static_cast<double>(ref[i])), 1e-6);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / denom);
    }
}

int threads_for_impl(const SoftmaxImpl& impl) {
    if (impl.name == "omp" || impl.name == "omp_vec") {
        return omp_get_max_threads();
    }
    return 1;
}

void write_csv_row(std::ostream& os, const std::string& task, const std::string& impl,
                   int M, int N, int threads, double time_ms,
                   double max_abs, double max_rel) {
    const double elems = static_cast<double>(M) * static_cast<double>(N);
    const double gflops = 5.0 * elems / (time_ms * 1e6);
    const double gbs = 8.0 * elems / (time_ms * 1e6);
    os << task << ',' << impl << ',' << M << ',' << N << ',' << threads << ','
       << std::fixed << std::setprecision(6) << time_ms << ','
       << std::setprecision(4) << gflops << ',' << gbs << ','
       << std::scientific << std::setprecision(4) << max_abs << ',' << max_rel << '\n';
}

void fill_input(std::vector<float>& x, int M, int N) {
    std::mt19937 gen(12345u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : x) {
        v = dist(gen);
    }
    if (M > 0 && N > 0) {
        x[0] += 1000.0f;
    }
    if (M > 1 && N > 0) {
        x[static_cast<std::size_t>(N)] -= 500.0f;
    }
}

int detect_physical_cores() {
    std::ifstream file("/proc/cpuinfo");
    std::string line;
    std::set<std::pair<int, int>> cores;
    int physical_id = -1;
    int core_id = -1;
    bool have_physical = false;
    bool have_core = false;

    auto flush = [&] {
        if (have_physical && have_core) {
            cores.insert({physical_id, core_id});
        }
        physical_id = core_id = -1;
        have_physical = have_core = false;
    };

    while (std::getline(file, line)) {
        if (line.empty()) {
            flush();
            continue;
        }
        const auto colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const int value = std::atoi(line.c_str() + colon + 1);
        if (line.rfind("physical id", 0) == 0) {
            physical_id = value;
            have_physical = true;
        } else if (line.rfind("core id", 0) == 0) {
            core_id = value;
            have_core = true;
        }
    }
    flush();

    if (!cores.empty()) {
        return static_cast<int>(cores.size());
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 1 ? static_cast<int>(hw / 2) : 1;
}

std::string read_cpu_model() {
    std::ifstream file("/proc/cpuinfo");
    std::string line;
    while (std::getline(file, line)) {
        if (line.rfind("model name", 0) == 0) {
            const auto colon = line.find(':');
            if (colon != std::string::npos) {
                std::string value = line.substr(colon + 1);
                const auto first = value.find_first_not_of(" \t");
                return first == std::string::npos ? std::string() : value.substr(first);
            }
        }
    }
    return "unknown";
}

std::string run_command(const std::string& cmd) {
    std::string result;
    FILE* pipe = popen((cmd + " 2>/dev/null").c_str(), "r");
    if (pipe == nullptr) {
        return result;
    }
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        result += buffer;
    }
    pclose(pipe);
    while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
        result.pop_back();
    }
    return result;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

void write_env_json(const std::filesystem::path& path, int physical_cores) {
    std::string gpu = "none";
#ifdef SOFTMAX_USE_CUDA
    if (cuda_available()) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            gpu = prop.name;
        }
    }
#endif
    const char* omp_env = std::getenv("OMP_NUM_THREADS");

    std::ofstream out(path);
    out << "{\n"
        << "  \"cpu_model\": \"" << json_escape(read_cpu_model()) << "\",\n"
        << "  \"gpu\": \"" << json_escape(gpu) << "\",\n"
        << "  \"gcc\": \"" << json_escape(run_command("g++ --version | head -n 1")) << "\",\n"
        << "  \"nvcc\": \"" << json_escape(run_command("nvcc --version | tail -n 1")) << "\",\n"
        << "  \"omp_num_threads_env\": \""
        << json_escape(omp_env != nullptr ? std::string(omp_env) : std::string("unset")) << "\",\n"
        << "  \"omp_max_threads\": " << omp_get_max_threads() << ",\n"
        << "  \"physical_cores\": " << physical_cores << "\n"
        << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
#ifdef SOFTMAX_USE_CUDA
    register_cuda_impl();
#endif

    const std::filesystem::path out_dir = (argc > 1) ? argv[1] : "results";
    std::filesystem::create_directories(out_dir);
    const auto csv_path = out_dir / "benchmark.csv";
    std::ofstream csv(csv_path);
    if (!csv) {
        std::fprintf(stderr, "Cannot write %s\n", csv_path.string().c_str());
        return 1;
    }
    csv << "task,impl,M,N,threads,time_ms,gflops,gbs,max_abs_err,max_rel_err\n";

    const auto impls = get_softmax_impls();
    const auto reference_it = std::find_if(impls.begin(), impls.end(),
                                           [](const SoftmaxImpl& impl) { return impl.is_reference; });
    if (reference_it == impls.end()) {
        std::fprintf(stderr, "Reference implementation not found\n");
        return 1;
    }
    const SoftmaxImpl reference = *reference_it;

    std::vector<std::pair<int, int>> cases;
    const int grid_ms[] = {128, 256, 512, 1024, 2048};
    const int grid_ns[] = {128, 256, 512, 1024, 2048};
    for (int m : grid_ms) {
        for (int n : grid_ns) {
            cases.emplace_back(m, n);
        }
    }
    std::sort(cases.begin(), cases.end());
    cases.erase(std::unique(cases.begin(), cases.end()), cases.end());

    const int physical_cores = detect_physical_cores();
    std::cout << "Implementations:";
    for (const auto& impl : impls) {
        std::cout << ' ' << impl.name;
    }
    std::cout << "\nOpenMP threads: " << omp_get_max_threads()
              << ", physical cores: " << physical_cores << "\n";

    for (const auto& [M, N] : cases) {
        const std::size_t elems = static_cast<std::size_t>(M) * N;
        std::vector<float> x(elems);
        std::vector<float> y(elems);
        std::vector<float> ref(elems);
        fill_input(x, M, N);

        reference.fn(x.data(), ref.data(), M, N);

        for (const auto& impl : impls) {
            if (impl.name == "cuda" && !cuda_available()) {
                continue;
            }
            const double time_ms = time_impl(impl, x.data(), y.data(), M, N);
            double max_abs = 0.0;
            double max_rel = 0.0;
            compute_errors(y.data(), ref.data(), elems, max_abs, max_rel);
            write_csv_row(csv, "softmax", impl.name, M, N, threads_for_impl(impl),
                          time_ms, max_abs, max_rel);
            std::cout << "softmax " << std::setw(8) << impl.name << " M=" << std::setw(5) << M
                      << " N=" << std::setw(5) << N << " t=" << std::setw(10) << std::fixed
                      << std::setprecision(4) << time_ms << " ms\n";
        }
    }

    const auto omp_it = std::find_if(impls.begin(), impls.end(),
                                     [](const SoftmaxImpl& impl) { return impl.name == "omp"; });
    if (omp_it != impls.end()) {
        const SoftmaxImpl omp_impl = *omp_it;
        const int saved_threads = omp_get_max_threads();
        for (const auto& sc : kScalingCases) {
            const std::size_t elems = static_cast<std::size_t>(sc.M) * sc.N;
            std::vector<float> x(elems);
            std::vector<float> y(elems);
            std::vector<float> ref(elems);
            fill_input(x, sc.M, sc.N);
            reference.fn(x.data(), ref.data(), sc.M, sc.N);

            for (int threads = 1; threads <= physical_cores; ++threads) {
                omp_set_num_threads(threads);
                const double time_ms = time_impl(omp_impl, x.data(), y.data(), sc.M, sc.N);
                double max_abs = 0.0;
                double max_rel = 0.0;
                compute_errors(y.data(), ref.data(), elems, max_abs, max_rel);
                write_csv_row(csv, "softmax_scaling", "omp", sc.M, sc.N, threads,
                              time_ms, max_abs, max_rel);
                std::cout << "scaling  M=" << std::setw(5) << sc.M << " N=" << std::setw(5)
                          << sc.N << " threads=" << std::setw(2) << threads << " t="
                          << std::setw(10) << std::fixed << std::setprecision(4) << time_ms
                          << " ms\n";
            }
        }
        omp_set_num_threads(saved_threads);
    }

    write_env_json(out_dir / "env.json", physical_cores);
    std::cout << "CSV: " << csv_path.string() << "\n";
    std::cout << "ENV: " << (out_dir / "env.json").string() << "\n";
    return 0;
}
