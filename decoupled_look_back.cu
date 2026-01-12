/**
 * Decoupled look back for prefix scan
 * Problem: calculate inclusive sum
 */

#include <cuda_runtime.h>
#include <iostream>
#include <vector>

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t err = (expr);                                               \
        if (err != cudaSuccess) {                                               \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)              \
                      << " (" << static_cast<int>(err) << ") at" << __FILE__    \
                      << ":" << __LINE__ << std::endl;                          \
            std::exit(1);                                                       \
        }                                                                       \
    }   while(0)

enum : unsigned int {FLAG_EMPTY = 0, FLAG_PARTIAL = 1, FLAG_COMPLETE = 2};

template<int ITEMS>
__global__ void sum_per_block(int *d_input, int *d_output, int N, int *d_block_sum, int *d_prefix, unsigned int *d_flags, int num_tiles, unsigned int *d_tile_counter) {
    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    int ITEMS_PER_BLOCK = blockSize * ITEMS;
    extern __shared__ int blockSum[];
    __shared__ int tile_id;
    __shared__ int carry_in;

    while(true) {
        if (tid == 0) tile_id = (int)atomicAdd(d_tile_counter, 1);
        __syncthreads();
        int tile = tile_id;
        if (tile >= num_tiles) return;

        int offset = tile * ITEMS_PER_BLOCK;
    
        for (int idx = tid; idx < ITEMS * blockSize; idx+=blockSize) {
            int globalIdx = offset + idx;
            blockSum[idx] = (globalIdx < N) ? d_input[globalIdx] : 0;
            
        }
        __syncthreads();

        for (int stride = 1; stride <= (ITEMS_PER_BLOCK >> 1); stride <<= 1) {
            __syncthreads();
            for (int index = (tid + 1) * (stride << 1) -  1; index < ITEMS_PER_BLOCK; index += blockSize * (stride << 1)) {
                blockSum[index] += blockSum[index - stride];
            }
        }
        __syncthreads();

        for (int stride = (ITEMS_PER_BLOCK >> 2); stride > 0; stride >>= 1) {
            __syncthreads();
            for (int index = (tid + 1) * (stride << 1) - 1; index + stride < ITEMS_PER_BLOCK; index += blockSize * (stride << 1)) {
                blockSum[index + stride] += blockSum[index];
            }
        }

        __syncthreads();

        

        if (tid == 0) {
            int my_partial = blockSum[ITEMS_PER_BLOCK - 1];
            d_block_sum[tile] = my_partial;
            __threadfence();
            atomicExch(&d_flags[tile], FLAG_PARTIAL);

            volatile unsigned int* vflags = d_flags;
            volatile int* vpartial = d_block_sum;
            volatile int* vprefix  = d_prefix;

            int carry = 0;
            int j = tile - 1;

            while (j >= 0) {
                unsigned int f = atomicAdd((unsigned int*)&vflags[j], 0);

                if (f == FLAG_EMPTY) {
                    continue;
                }

                __threadfence();

                if (f == FLAG_PARTIAL) {
                    carry += vpartial[j];
                    --j;
                    continue;
                }

                carry += vprefix[j];
                break;
            }

            carry_in = carry;

            int my_prefix = carry + my_partial;
            d_prefix[tile] = my_prefix;
            __threadfence();
            atomicExch(&d_flags[tile], FLAG_COMPLETE);
        }
        __syncthreads();

        int add = carry_in;
        for (int idx = tid; idx < ITEMS * blockSize; idx += blockSize) {
            int globalIdx = offset + idx;
            if (globalIdx < N) d_output[globalIdx] = blockSum[idx] + add;
        }
        __syncthreads();
    }
}

static bool validate_full_scan(const int *h_input, const int *d_output, int N) {
    std::vector<int> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_output, (size_t)N * sizeof(int), cudaMemcpyDeviceToHost));

    long long run = 0;
    for (int i = 0; i < N; ++i) {
        run += h_input[i];
        int exp = (int)run;
        int got = h_out[i];
        if (got != exp) {
            std::cerr << "Mismatch at i=" << i << " got=" << got << " expected=" << exp << "\n";
            return false;
        }
    }
    return true;
}


int main() {
    int N = (1 << 30) + (1 << 25);

    int *h_input = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_input, N * sizeof(int)));

    std::srand(123);
    for (int i = 0; i < N; i++) h_input[i] = std::rand() % 3;

    int *d_input = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, N * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice));

    int *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_output, N * sizeof(int)));

    constexpr int ITEMS = 4;
    const int threads = 256;
    const int ITEMS_PER_BLOCK = threads * ITEMS; // 1024
    int num_tiles = (N + ITEMS_PER_BLOCK - 1) / ITEMS_PER_BLOCK;

    int *d_block_sum = nullptr;
    CUDA_CHECK(cudaMalloc(&d_block_sum, num_tiles * sizeof(int)));

    unsigned int *d_flags = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flags, num_tiles * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_flags, 0, num_tiles * sizeof(unsigned int)));

    int *d_prefix = nullptr;
    CUDA_CHECK(cudaMalloc(&d_prefix, num_tiles * sizeof(int)));

    unsigned int *d_tile_counter = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tile_counter, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_tile_counter, 0, sizeof(unsigned int)));

    cudaDeviceProp prop{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int blocks = prop.multiProcessorCount * 4;

    size_t shmem = static_cast<size_t>(ITEMS_PER_BLOCK) * sizeof(int);
    sum_per_block<ITEMS><<<blocks, threads, shmem>>>(d_input, d_output, N, d_block_sum, d_prefix, d_flags, num_tiles, d_tile_counter);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    bool ok = validate_full_scan(h_input, d_output, N);
    std::cout << (ok ? "PASS" : "FAIL")
              << " (inclusive scan, blocks=" << blocks
              << ", tile_items=" << ITEMS_PER_BLOCK << ")\n";

    CUDA_CHECK(cudaFree(d_block_sum));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_flags));
    CUDA_CHECK(cudaFree(d_prefix));
    CUDA_CHECK(cudaFree(d_tile_counter));
    CUDA_CHECK(cudaFreeHost(h_input));

    return ok ? 0 : 1;
}