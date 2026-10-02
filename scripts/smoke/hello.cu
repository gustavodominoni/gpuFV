// Toolchain smoke test: device query, FP64 math through the CUDA math
// headers (the glibc >= 2.41 conflict shows up at compile time), a device
// lambda and a CUB reduction.

#include <cmath>
#include <cstdio>
#include <vector>

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err_));                           \
            return 1;                                                         \
        }                                                                     \
    } while (0)

template<class F>
__global__ void forAllKernel(int n, F f)
{
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n;
         i += gridDim.x*blockDim.x)
    {
        f(i);
    }
}

int main()
{
    int driverVersion = 0, runtimeVersion = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driverVersion));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s  sm_%d%d  %.1f GB  SMs %d\n", prop.name,
                prop.major, prop.minor, prop.totalGlobalMem/1073741824.0,
                prop.multiProcessorCount);
    std::printf("Driver CUDA %d, runtime CUDA %d\n", driverVersion,
                runtimeVersion);

    const int n = 1 << 20;
    double* x = nullptr;
    double* sum = nullptr;
    CUDA_CHECK(cudaMalloc(&x, n*sizeof(double)));
    CUDA_CHECK(cudaMalloc(&sum, sizeof(double)));

    forAllKernel<<<256, 256>>>
    (
        n,
        [=] __device__ (int i)
        {
            const double t = (i + 0.5)/n;
            x[i] = std::exp(-t)*std::cos(M_PI*t) + std::sqrt(t);
        }
    );
    CUDA_CHECK(cudaGetLastError());

    void* tmp = nullptr;
    size_t tmpBytes = 0;
    CUDA_CHECK(cub::DeviceReduce::Sum(tmp, tmpBytes, x, sum, n));
    CUDA_CHECK(cudaMalloc(&tmp, tmpBytes));
    CUDA_CHECK(cub::DeviceReduce::Sum(tmp, tmpBytes, x, sum, n));

    double gpuSum = 0;
    CUDA_CHECK(cudaMemcpy(&gpuSum, sum, sizeof(double),
                          cudaMemcpyDeviceToHost));

    double cpuSum = 0;
    for (int i = 0; i < n; i++)
    {
        const double t = (i + 0.5)/n;
        cpuSum += std::exp(-t)*std::cos(M_PI*t) + std::sqrt(t);
    }

    const double relDiff = std::abs(gpuSum - cpuSum)/std::abs(cpuSum);
    std::printf("Sum GPU %.15e CPU %.15e rel diff %.2e\n", gpuSum, cpuSum,
                relDiff);

    cudaFree(tmp);
    cudaFree(sum);
    cudaFree(x);

    if (relDiff > 1e-12)
    {
        std::printf("FAILED\n");
        return 1;
    }
    std::printf("PASSED\n");
    return 0;
}
