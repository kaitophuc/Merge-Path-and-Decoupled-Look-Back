#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib> 
#include <climits> 
#include <cstring>
#include <vector>

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _err = (expr);                                                       \
        if (_err != cudaSuccess) {                                                       \
            std::cerr << "CUDA error: " << cudaGetErrorString(_err)                      \
                      << " (" << static_cast<int>(_err) << ") at " << __FILE__           \
                      << ":" << __LINE__ << std::endl;                                   \
            std::exit(1);                                                                \
        }                                                                                \
    } while(0)

__device__ int merge_path_find_row (const int *row_end, int M, int nnz, int k) {
    int i_low = max(k - nnz, 0);
    int i_hi = min(k, M);
    while (i_low <= i_hi) {
        int i = ((i_low + i_hi) >> 1);
        int j = k - i;
        if (i > 0 && j < nnz && row_end[i - 1] > j) i_hi = i - 1;
        else if(j > 0 && i < M && j - 1 >= row_end[i]) i_low = i + 1;
        else return i;
    }
    return i_low;
}

template <int ITEMS>
__global__ void sum_row_merge_partition(const int *d_input, const int *d_offset, int M, int nnz, int *d_sum) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int k_curr = tid * ITEMS;
    if (k_curr >= M + nnz) return;
    int k_next = min(M + nnz, k_curr + ITEMS);

    int count = k_next - k_curr;

    const int* row_end = d_offset + 1;

    int i = merge_path_find_row(row_end, M, nnz, k_curr);
    int j = k_curr - i;

    int acc = 0;
    #pragma unroll
    for (int idx = 0; idx < count; idx++) {
        int next_row_end = (i < M) ? row_end[i] : INT_MAX;
        if (i < M && next_row_end <= j) {
            atomicAdd(&d_sum[i], acc);
            acc = 0;
            ++i;
        }
        else {
            if (j < nnz) acc += d_input[j];
            ++j;
        }
    }
    if (i < M && acc != 0) atomicAdd(&d_sum[i], acc);
}

// Naive reference GPU kernel: one thread computes one CSR row sum.
__global__ void sum_row_naive_per_row(const int *d_input, const int *d_offset, int M, int *d_sum) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    int begin = d_offset[row];
    int end = d_offset[row + 1];
    int s = 0;
    for (int p = begin; p < end; ++p) s += d_input[p];
    d_sum[row] = s;
}

static std::vector<int> cpu_row_sum_ref(const int *values, const int *offset, int M) {
    std::vector<int> ref(M, 0);
    for (int r = 0; r < M; r++) {
        int begin = offset[r];
        int end = offset[r + 1];
        int s = 0;
        for (int p = begin; p < end; p++) s += values[p];
        ref[r] = s;
    }
    return ref;
}

int main() {
    int M = 1000000;
    int nnz = 0;
    int *offset, *h_input;

    CUDA_CHECK(cudaMallocHost(&offset, (M + 1) * sizeof(int)));
    for (int i = 0; i < M; i++) {
        offset[i] = nnz;
        nnz += std::rand() % 1000;
    }
    offset[M] = nnz;
    CUDA_CHECK(cudaMallocHost(&h_input, nnz * sizeof(int)));
    for (int i = 0; i < nnz; i++) h_input[i] = std::rand() % 20;

    int *d_offset, *d_input;
    CUDA_CHECK(cudaMalloc(&d_offset, (M + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_input, nnz * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_offset, offset, (M + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, nnz * sizeof(int), cudaMemcpyHostToDevice));

    int *d_sum_merge = nullptr;
    int *d_sum_naive = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sum_merge, M * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sum_naive, M * sizeof(int)));
    
    int *h_sum_merge = nullptr;
    int *h_sum_naive = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_sum_merge, M * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h_sum_naive, M * sizeof(int)));

    constexpr int ITEMS = 8;
    int threads = 256;
    int items_per_block = threads * ITEMS;
    int blocks = (M + nnz + items_per_block - 1) / items_per_block;

    // Naive kernel launch config (1 thread per row)
    int blocks_rows = (M + threads - 1) / threads;

    // --- Time only the two kernels (exclude cudaMalloc/cudaMemcpy/cudaMemset/etc.) ---
    cudaEvent_t start_evt, stop_evt;
    CUDA_CHECK(cudaEventCreate(&start_evt));
    CUDA_CHECK(cudaEventCreate(&stop_evt));

    // Kernel 1: merge-path row sum
    CUDA_CHECK(cudaMemset(d_sum_merge, 0, M * sizeof(int))); // outside timing
    CUDA_CHECK(cudaEventRecord(start_evt));
    sum_row_merge_partition<ITEMS><<<blocks, threads>>>(d_input, d_offset, M, nnz, d_sum_merge);
    CUDA_CHECK(cudaEventRecord(stop_evt));
    CUDA_CHECK(cudaEventSynchronize(stop_evt));
    CUDA_CHECK(cudaGetLastError());
    float ms_merge = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_merge, start_evt, stop_evt));

    // Kernel 2: naive per-row row sum
    CUDA_CHECK(cudaMemset(d_sum_naive, 0, M * sizeof(int))); // outside timing
    CUDA_CHECK(cudaEventRecord(start_evt));
    sum_row_naive_per_row<<<blocks_rows, threads>>>(d_input, d_offset, M, d_sum_naive);
    CUDA_CHECK(cudaEventRecord(stop_evt));
    CUDA_CHECK(cudaEventSynchronize(stop_evt));
    CUDA_CHECK(cudaGetLastError());
    float ms_naive = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_naive, start_evt, stop_evt));

    std::vector<int> ref = cpu_row_sum_ref(h_input, offset, M);

    CUDA_CHECK(cudaMemcpy(h_sum_merge, d_sum_merge, M * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sum_naive, d_sum_naive, M * sizeof(int), cudaMemcpyDeviceToHost));

    size_t bad = 0;
    for (int r = 0; r < M; r++) {
        if (h_sum_merge[r] != ref[r]) {
            if (bad < 10) {
                std::cerr << "[merge] Mismatch row " << r << ": got " << h_sum_merge[r]
                          << ", expected " << ref[r]
                          << " (offset[" << r << "]=" << offset[r]
                          << ", offset[" << (r + 1) << "]=" << offset[r + 1] << ")\n";
            }
            bad++;
        }
    }

    size_t bad_naive = 0;
    for (int r = 0; r < M; r++) {
        if (h_sum_naive[r] != ref[r]) {
            if (bad_naive < 10) {
                std::cerr << "[naive] Mismatch row " << r << ": got " << h_sum_naive[r]
                          << ", expected " << ref[r]
                          << " (offset[" << r << "]=" << offset[r]
                          << ", offset[" << (r + 1) << "]=" << offset[r + 1] << ")\n";
            }
            bad_naive++;
        }
    }

    if (bad == 0 && bad_naive == 0) {
        std::cout << "PASS (M=" << M << ", nnz=" << nnz << ")\n";
    } else {
        std::cout << "FAIL merge_mismatches=" << bad << " naive_mismatches=" << bad_naive
                  << " (M=" << M << ", nnz=" << nnz << ")\n";
    }

    std::cout << "Time(ms): merge_path=" << ms_merge << " naive=" << ms_naive << "\n";

    CUDA_CHECK(cudaEventDestroy(start_evt));
    CUDA_CHECK(cudaEventDestroy(stop_evt));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_offset));
    CUDA_CHECK(cudaFree(d_sum_merge));
    CUDA_CHECK(cudaFree(d_sum_naive));
    CUDA_CHECK(cudaFreeHost(offset));
    CUDA_CHECK(cudaFreeHost(h_input));
    CUDA_CHECK(cudaFreeHost(h_sum_merge));
    CUDA_CHECK(cudaFreeHost(h_sum_naive));

    return (bad == 0 && bad_naive == 0) ? 0 : 1;
}