#ifndef OPENMM_CUDA_CUDAFORCE_KERNEL_RUNNER_H_
#define OPENMM_CUDA_CUDAFORCE_KERNEL_RUNNER_H_

#include "CUDAKernelTypes.h"
#include <string>

namespace CUDAForcePlugin {

class CudaForceKernelRunner {
public:
    CudaForceKernelRunner(const std::string& libraryPath, const std::string& entryPoint);
    ~CudaForceKernelRunner();

    CudaForceKernelRunner(const CudaForceKernelRunner&) = delete;
    CudaForceKernelRunner& operator=(const CudaForceKernelRunner&) = delete;

    void preload() const;
    bool prepare(const CUDAKernelArgs& args) const;
    void execute(const CUDAKernelArgs& args) const;

private:
    typedef int (*PreloadEntryPoint)();
    typedef int (*PrepareEntryPoint)(const CUDAKernelArgs*);

    void* libraryHandle;
    CUDAKernelEntryPoint kernel;
    PreloadEntryPoint preloadKernel;
    PrepareEntryPoint prepareKernel;
    std::string entryPoint;
};

} // namespace CUDAForcePlugin

#endif
