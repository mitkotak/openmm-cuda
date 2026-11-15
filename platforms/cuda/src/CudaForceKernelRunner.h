#ifndef OPENMM_CUDA_CUDAFORCE_KERNEL_RUNNER_H_
#define OPENMM_CUDA_CUDAFORCE_KERNEL_RUNNER_H_

#include "CUDAKernelTypes.h"
#include <string>
#include <vector>

namespace CUDAForcePlugin {

/** The entry points of one kernel library (CUDAKernelTypes.h); a failing status throws. */
class CudaForceKernelRunner {
public:
    CudaForceKernelRunner(const std::string& libraryPath, const std::string& entryPoint);
    ~CudaForceKernelRunner();

    CudaForceKernelRunner(const CudaForceKernelRunner&) = delete;
    CudaForceKernelRunner& operator=(const CudaForceKernelRunner&) = delete;

    void preload() const;
    /** The radii E_neighbors asks for (empty without E_neighbors). */
    std::vector<double> neighborRadii() const;
    /** True when the library asks for a graph recapture. */
    bool prepare(const CUDAKernelArgs& args) const;
    void execute(const CUDAKernelArgs& args) const;
    /** The bytes of each requested scratch buffer (empty without E_scratch). */
    std::vector<long long> scratch(const CUDAKernelArgs& args) const;
    const std::vector<CUDAKernelOutput>& outputs() const {
        return outputTable;
    }
    void output(int index, void* destination, const CUDAKernelArgs& args) const;
    /** The library's text for latch bits `bits` (nonzero). */
    std::string latches(uint32_t bits) const;

private:
    void* libraryHandle;
    CUDAKernelEntryPoint kernel;
    CUDAKernelPreload preloadKernel;
    CUDAKernelNeighbors neighborsKernel;
    CUDAKernelPrepare prepareKernel;
    CUDAKernelScratch scratchKernel;
    CUDAKernelOutputWriter outputKernel;
    CUDAKernelLatches latchesKernel;
    std::vector<CUDAKernelOutput> outputTable;
    std::string entryPoint;
};

} // namespace CUDAForcePlugin

#endif
