#ifndef OPENMM_CUDA_CUDAFORCE_KERNEL_FACTORY_H_
#define OPENMM_CUDA_CUDAFORCE_KERNEL_FACTORY_H_

#include "openmm/KernelFactory.h"
#include "openmm/cuda/CudaPlatform.h"

namespace CUDAForcePlugin {

class CudaForceKernelFactory : public OpenMM::KernelFactory {
public:
    OpenMM::KernelImpl* createKernelImpl(std::string name, const OpenMM::Platform& platform,
                                         OpenMM::ContextImpl& context) const override;
};

} // namespace CUDAForcePlugin

#endif
