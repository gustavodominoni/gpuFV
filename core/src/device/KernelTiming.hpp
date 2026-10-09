// Opt-in per-kernel GPU timing for profiling (GPUFV_KERNEL_TIMING=1).
//
// Every parallelFor launch is bracketed by two CUDA events (no
// synchronisation; results are unchanged) and charged to its lambda, named
// after the enclosing function and the lambda's index in it. The engine's
// stage report (GPUFV_STAGE_TIMING) then lists the kernels by GPU time.
// Nsight Systems does not trace kernels under WSL, so this is the kernel
// view there. Launches during stream capture (CUDA graphs) and kernels not
// launched through parallelFor (CUB, the multigrid's own kernels, memsets)
// are not timed. A kernel's time includes the launch latency when the GPU
// was idle waiting for it.

#pragma once

#include <string>

#include <cuda_runtime.h>

namespace gpufv
{
namespace kernelTiming
{

//- GPUFV_KERNEL_TIMING is set (and not 0); read once
bool enabled();

//- Start timing a launch on stream; returns a slot for end(), or -1 if the
//  stream is being captured
int begin(const char* key, cudaStream_t stream);

//- Stop timing the launch started with begin()
void end(int slot, cudaStream_t stream);

//- Kernel table per step since the last report or reset (synchronises on
//  the recorded events), then reset; empty if timing is off
std::string report(double nSteps);

} // namespace kernelTiming
} // namespace gpufv
