#ifndef OPENMM_CUDAFORCE_KERNELS_H_
#define OPENMM_CUDAFORCE_KERNELS_H_

#include "CUDAForce.h"
#include "openmm/KernelImpl.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include <string>

namespace CUDAForcePlugin {

class CalcCUDAForceKernel : public OpenMM::KernelImpl {
public:
    static std::string Name() {
        return "CalcCUDAForce";
    }
    CalcCUDAForceKernel(std::string name, const OpenMM::Platform& platform) : OpenMM::KernelImpl(name, platform) {
    }

    virtual void initialize(const OpenMM::System& system, const CUDAForce& force) = 0;
    virtual double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) = 0;
};

} // namespace CUDAForcePlugin

#endif
