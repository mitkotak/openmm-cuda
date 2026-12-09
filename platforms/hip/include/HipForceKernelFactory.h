#ifndef OPENMM_HIP_CUDAFORCE_KERNEL_FACTORY_H_
#define OPENMM_HIP_CUDAFORCE_KERNEL_FACTORY_H_

#include "openmm/KernelFactory.h"
#include "openmm/hip/HipPlatform.h"

namespace CUDAForcePlugin {

class HipForceKernelFactory : public OpenMM::KernelFactory {
public:
    OpenMM::KernelImpl* createKernelImpl(std::string name, const OpenMM::Platform& platform,
                                         OpenMM::ContextImpl& context) const override;
};

} // namespace CUDAForcePlugin

#endif
