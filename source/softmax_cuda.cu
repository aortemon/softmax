#include "softmax.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

constexpr int kBlockSize = 256;

__global__ void row_max_kernel(const float* __restrict__ x,
                               float* __restrict__ row_max,
                               int N) {
    const int row = blockIdx.x;
    const float* r = x + static_cast<std::size_t>(row) * N;

    __shared__ float sdata[kBlockSize];
    float local = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        local = fmaxf(local, r[j]);
    }
    sdata[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        row_max[row] = sdata[0];
    }
}

__global__ void row_exp_sum_kernel(const float* __restrict__ x,
                                   const float* __restrict__ row_max,
                                   float* __restrict__ y,
                                   int N) {
    const int row = blockIdx.x;
    const float* r = x + static_cast<std::size_t>(row) * N;
    float* out = y + static_cast<std::size_t>(row) * N;
    const float m = row_max[row];

    __shared__ float sdata[kBlockSize];
    float local = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        local += expf(r[j] - m);
    }
    sdata[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        sdata[0] = 1.0f / sdata[0];
    }
    __syncthreads();

    const float inv_sum = sdata[0];
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        out[j] = expf(r[j] - m) * inv_sum;
    }
}

float* g_dx = nullptr;
float* g_dy = nullptr;
float* g_dmax = nullptr;
std::size_t g_elems_capacity = 0;
std::size_t g_rows_capacity = 0;
std::mutex g_buffer_mutex;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        std::abort();
    }
}

void ensure_capacity(std::size_t elems, std::size_t rows) {
    if (elems > g_elems_capacity) {
        if (g_dx != nullptr) {
            check_cuda(cudaFree(g_dx), "cudaFree(dx)");
        }
        if (g_dy != nullptr) {
            check_cuda(cudaFree(g_dy), "cudaFree(dy)");
        }
        check_cuda(cudaMalloc(&g_dx, elems * sizeof(float)), "cudaMalloc(dx)");
        check_cuda(cudaMalloc(&g_dy, elems * sizeof(float)), "cudaMalloc(dy)");
        g_elems_capacity = elems;
    }
    if (rows > g_rows_capacity) {
        if (g_dmax != nullptr) {
            check_cuda(cudaFree(g_dmax), "cudaFree(dmax)");
        }
        check_cuda(cudaMalloc(&g_dmax, rows * sizeof(float)), "cudaMalloc(dmax)");
        g_rows_capacity = rows;
    }
}

void softmax_cuda(const float* x, float* y, int M, int N) {
    if (M <= 0 || N <= 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_buffer_mutex);
    const std::size_t elems = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
    ensure_capacity(elems, static_cast<std::size_t>(M));

    check_cuda(cudaMemcpy(g_dx, x, elems * sizeof(float), cudaMemcpyHostToDevice),
               "cudaMemcpy(H2D)");

    row_max_kernel<<<M, kBlockSize>>>(g_dx, g_dmax, N);
    check_cuda(cudaGetLastError(), "row_max_kernel launch");

    row_exp_sum_kernel<<<M, kBlockSize>>>(g_dx, g_dmax, g_dy, N);
    check_cuda(cudaGetLastError(), "row_exp_sum_kernel launch");

    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    check_cuda(cudaMemcpy(y, g_dy, elems * sizeof(float), cudaMemcpyDeviceToHost),
               "cudaMemcpy(D2H)");
}

}  // namespace

void register_cuda_impl() {
    static std::once_flag flag;
    std::call_once(flag, [] {
        register_softmax_impl({"cuda", &softmax_cuda, false});
    });
}
