// Fused row-wise softmax kernel
// Each thread block handles one row of the input matrix.
// Computes: out[i] = exp(in[i] - max(row)) / sum(exp(in[j] - max(row)))

#include <cuda_runtime.h>
#include <float.h>

__global__ void softmax_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int          num_cols
) {
    // Each block = one row
    int row = blockIdx.x;
    const float* row_in  = input  + row * num_cols;
    float*       row_out = output + row * num_cols;

    // Step 1: find max across the row (for numerical stability)
    float max_val = -FLT_MAX;
    for (int col = threadIdx.x; col < num_cols; col += blockDim.x) {
        max_val = fmaxf(max_val, row_in[col]);
    }
    // TODO: warp/block reduction for max_val

    // Step 2: compute exp(x - max) and sum
    float sum = 0.0f;
    for (int col = threadIdx.x; col < num_cols; col += blockDim.x) {
        sum += expf(row_in[col] - max_val);
    }
    // TODO: warp/block reduction for sum

    // Step 3: normalize
    for (int col = threadIdx.x; col < num_cols; col += blockDim.x) {
        row_out[col] = expf(row_in[col] - max_val) / sum;
    }
}
