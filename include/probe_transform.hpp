/**
 * @file probe_transform.hpp
 * @brief Encoder step 1: the transform tile on wgmma (src/probe_transform_wgmma.cu)
 *
 * 64 blocks (rows of 64 halves: pixel - 128, integers, exact in half) times B = B_hi + B_lo
 * (include/jpeg_tables.hpp): D (64 x 64, f32) = X . B_hi + X . B_lo, then Q = round half away from zero
 * (as libjpeg). Eight wgmma m64n64k16: K = 64 in four steps, for B_hi then B_lo, into the same f32
 * accumulators. A (the blocks) and B are K-major with the 128 B swizzle, hfft's proven layout (LBO 16,
 * SBO 1024, k step +32 B): a block is exactly one 128 B row, a column of B (64 halves) one 128 B row.
 * The columns of B are in zigzag order, so row m of Q is block m in the entropy coder's order.
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <string>

namespace HJPG {

struct probe_transform_t
{
    static constexpr int M = 64; ///< blocks (rows of A, D, Q)
    static constexpr int K = 64; ///< values per block
    static constexpr int N = 64; ///< coefficients per block (zigzag order)

    /// True when the current device has compute capability 9.0 and the build has sm_90a code
    static bool available(std::string &why);

    /**
     * @brief D = X . B_hi + X . B_lo and Q = round(D) on the device; X M x K, B_hi / B_lo K x N, D and Q
     *        M x N, all row-major. Synchronous (waits for the stream).
     */
    static void run(const __half *X, const __half *B_hi, const __half *B_lo, float *D, int *Q, cudaStream_t stream);
};

} // namespace HJPG
