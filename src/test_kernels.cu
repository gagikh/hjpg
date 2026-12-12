/**
 * @file test_kernels.cu
 * @brief Device helpers of include/test_kernels.hpp: the SM clock
 */

#include <common.hpp>
#include <test_kernels.hpp>

#include <cuda_runtime.h>

namespace HJPG {

namespace {

/// One thread: clock64 cycles and %globaltimer nanoseconds over a spin of at least ns nanoseconds
__global__ void clock_kernel(long long ns, long long *out)
{
    long long t0 = 0;
    long long t1 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    const auto c0 = clock64();
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < ns);
    const auto c1 = clock64();
    out[0] = c1 - c0;
    out[1] = t1 - t0;
}

} // namespace

double sm_clock_mhz(cudaStream_t stream, int us)
{
    long long *out = nullptr;
    CUDA_CHECK(cudaMalloc(&out, 2 * sizeof(long long)));
    clock_kernel<<<1, 1, 0, stream>>>(1000LL * us, out);
    CUDA_CHECK(cudaGetLastError());
    long long host[2] = {};
    CUDA_CHECK(cudaMemcpyAsync(host, out, sizeof(host), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(out);
    return 0 < host[1] ? 1e3 * double(host[0]) / double(host[1]) : 0.0;
}

} // namespace HJPG
