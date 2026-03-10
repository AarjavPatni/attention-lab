// Fused row-wise softmax kernel
// Each thread block handles one row of the input matrix.
// Computes: out[i] = exp(in[i] - max(row)) / sum(exp(in[j] - max(row)))
//
// Reduction strategy (two levels):
//   1. Warp-level:  __shfl_down_sync — threads within a warp exchange registers
//                  directly, no shared memory needed, 5 iterations for 32 threads.
//   2. Block-level: warp lane-0s write into shared memory; first warp reduces
//                  those partial results down to a single value in smem[0].

#include <cuda_runtime.h>
#include <float.h>

#define WARP_SIZE 32
#define FULL_MASK 0xffffffff

// Warp-level max reduction: returns the maximum val across all 32 lanes.
__device__ float warp_reduce_max(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val = fmaxf(val, __shfl_down_sync(FULL_MASK, val, offset));
    return val;
}

// Warp-level sum reduction: returns the sum of val across all 32 lanes.
__device__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(FULL_MASK, val, offset);
    return val;
}

// Block-level max reduction using the two functions above.
// Each warp reduces independently; warp 0 then reduces the partial results.
// smem must have at least (blockDim.x / WARP_SIZE) elements.
__device__ float block_reduce_max(float val, float* smem) {
    int lane = threadIdx.x % WARP_SIZE;
    int wid  = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) smem[wid] = val;
    __syncthreads();

    // Only the first warp reads back from shared memory and does the final reduce.
    int num_warps = blockDim.x / WARP_SIZE;
    val = (threadIdx.x < num_warps) ? smem[lane] : -FLT_MAX;
    if (wid == 0) val = warp_reduce_max(val);

    __syncthreads();
    return val;
}

// Block-level sum reduction, same two-level pattern.
__device__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x % WARP_SIZE;
    int wid  = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) smem[wid] = val;
    __syncthreads();

    int num_warps = blockDim.x / WARP_SIZE;
    val = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);

    __syncthreads();
    return val;
}

__global__ void softmax_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int          num_cols
) {
    // Shared memory split: first half for max reduction, second half for sum.
    // Max 32 warps per block (blockDim.x <= 1024).
    __shared__ float smem[64];
    float* smem_max = smem;
    float* smem_sum = smem + 32;

    int row = blockIdx.x;
    const float* row_in  = input  + row * num_cols;
    float*       row_out = output + row * num_cols;

    // Step 1: find max across the row (for numerical stability).
    float max_val = -FLT_MAX;
    for (int col = threadIdx.x; col < num_cols; col += blockDim.x)
        max_val = fmaxf(max_val, row_in[col]);
    max_val = block_reduce_max(max_val, smem_max);
    // After block_reduce_max, only thread 0 in warp 0 holds the true max.
    // Broadcast via smem so every thread can read it.
    if (threadIdx.x == 0) smem_max[0] = max_val;
    __syncthreads();
    max_val = smem_max[0];

    // Step 2: compute exp(x - max) and accumulate sum.
    float sum = 0.0f;
    for (int col = threadIdx.x; col < num_cols; col += blockDim.x)
        sum += expf(row_in[col] - max_val);
    sum = block_reduce_sum(sum, smem_sum);
    if (threadIdx.x == 0) smem_sum[0] = sum;
    __syncthreads();
    sum = smem_sum[0];

    // Step 3: normalize.
    for (int col = threadIdx.x; col < num_cols; col += blockDim.x)
        row_out[col] = expf(row_in[col] - max_val) / sum;
}
