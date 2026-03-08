/**
 * Tiled Matrix Multiplication Kernel (GEMM)
 * C = alpha * (A * B) + beta * C
 * 
 * This kernel uses Local Memory (SRAM) for tiling to reduce global memory bandwidth pressure.
 * It also uses vector types (float4) and loop unrolling for performance.
 */

#define TILE_SIZE 16

__kernel void gemm_tiled(
    const int M, const int N, const int K,
    const float alpha,
    __global const float* A,
    __global const float* B,
    const float beta,
    __global float* C)
{
    // Thread identifiers
    int row = get_global_id(0);
    int col = get_global_id(1);
    
    int local_row = get_local_id(0);
    int local_col = get_local_id(1);
    
    // Local memory for tiles
    __local float tileA[TILE_SIZE][TILE_SIZE];
    __local float tileB[TILE_SIZE][TILE_SIZE];
    
    float sum = 0.0f;
    
    // Loop over tiles
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        // Cooperative load: each thread loads one element of each tile
        if (row < M && (t * TILE_SIZE + local_col) < K) {
            tileA[local_row][local_col] = A[row * K + t * TILE_SIZE + local_col];
        } else {
            tileA[local_row][local_col] = 0.0f;
        }
        
        if (col < N && (t * TILE_SIZE + local_row) < K) {
            tileB[local_row][local_col] = B[(t * TILE_SIZE + local_row) * N + col];
        } else {
            tileB[local_row][local_col] = 0.0f;
        }
        
        // Wait for all threads to finish loading
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Compute tile product
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tileA[local_row][k] * tileB[k][local_col];
        }
        
        // Ensure computation is done before loading next tile
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    // Write result
    if (row < M && col < N) {
        C[row * N + col] = alpha * sum + beta * C[row * N + col];
    }
}
