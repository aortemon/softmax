#pragma once

void softmax_naive(const float* x, float* y, int M, int N);
void softmax_omp(const float* x, float* y, int M, int N);
void softmax_omp_vec(const float* x, float* y, int M, int N);
