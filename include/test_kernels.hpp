/**
 * @file test_kernels.hpp
 * @brief Small device helpers for the tests and benchmarks: the SM clock on the GPU (src/test_kernels.cu)
 */

#pragma once

#include <cuda_runtime_api.h>

namespace HJPG {

/**
 * @brief The SM clock now, in MHz: one thread spins for about @p us microseconds and divides the
 *        clock64 cycles by the %globaltimer nanoseconds (synchronous; the SMs share one clock)
 */
double sm_clock_mhz(cudaStream_t stream, int us = 2000);

} // namespace HJPG
