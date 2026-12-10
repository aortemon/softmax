#pragma once

#include <string>
#include <vector>

using SoftmaxFn = void (*)(const float* x, float* y, int M, int N);

struct SoftmaxImpl {
    std::string name;
    SoftmaxFn fn;
    bool is_reference;
};

void register_softmax_impl(const SoftmaxImpl& impl);

std::vector<SoftmaxImpl> get_softmax_impls();

#ifdef SOFTMAX_USE_CUDA
void register_cuda_impl();
#endif
