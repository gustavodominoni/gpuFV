// CUDA error checking and the parallelFor launch helper.

#pragma once

#include <algorithm>
#include <string>
#include <typeinfo>

#include <cuda_runtime.h>

#include "device/KernelTiming.hpp"
#include "gpufv/Error.hpp"
#include "gpufv/Types.hpp"

#define GPUFV_CUDA_CHECK(call)                                                \
    ::gpufv::detail::cudaCheck((call), #call, __FILE__, __LINE__)

namespace gpufv
{
namespace detail
{

inline void cudaCheck
(
    const cudaError_t err,
    const char* expr,
    const char* file,
    const int line
)
{
    if (err != cudaSuccess)
    {
        throw Error
        (
            ErrorCode::cuda,
            std::string(file) + ":" + std::to_string(line) + ": " + expr
          + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err)
        );
    }
}

} // namespace detail


#ifdef __CUDACC__

template<class F>
__global__ void parallelForKernel(const label n, F f)
{
    for
    (
        label i = blockIdx.x*blockDim.x + threadIdx.x;
        i < n;
        i += blockDim.x*gridDim.x
    )
    {
        f(i);
    }
}

//- parallelFor with the name the kernel timer charges it to (launch helpers
//  that wrap a caller's lambda pass the caller's lambda type name)
template<class F>
void parallelForNamed
(
    const label n,
    F f,
    const char* timingKey,
    cudaStream_t stream
)
{
    if (n <= 0)
    {
        return;
    }

    constexpr int blockSize = 256;
    const label nBlocks = std::min<label>((n + blockSize - 1)/blockSize, 1 << 20);

    const int timing =
        kernelTiming::enabled() ? kernelTiming::begin(timingKey, stream) : -1;
    parallelForKernel<<<nBlocks, blockSize, 0, stream>>>(n, f);
    GPUFV_CUDA_CHECK(cudaGetLastError());
    if (timing >= 0)
    {
        kernelTiming::end(timing, stream);
    }
}

//- Run f(i) for i in [0, n) on the device, like OpenFOAM's forAll
template<class F>
void parallelFor(const label n, F f, cudaStream_t stream = nullptr)
{
    parallelForNamed(n, f, typeid(F).name(), stream);
}

#endif

} // namespace gpufv
