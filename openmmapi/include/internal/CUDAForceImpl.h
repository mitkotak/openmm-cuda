#ifndef OPENMM_CUDAFORCE_FORCE_IMPL_H_
#define OPENMM_CUDAFORCE_FORCE_IMPL_H_

#include "CUDAForce.h"
#include "CUDAKernels.h"
#include "openmm/Kernel.h"
#include "openmm/internal/ForceImpl.h"
#include <map>
#include <string>
#include <vector>

namespace CUDAForcePlugin {

class OPENMM_EXPORT_CUDAFORCE CUDAForceImpl : public OpenMM::ForceImpl {
public:
    explicit CUDAForceImpl(const CUDAForce& owner);
    void initialize(OpenMM::ContextImpl& context) override;
    const CUDAForce& getOwner() const {
        return owner;
    }
    void updateContextState(OpenMM::ContextImpl& context, bool& forcesInvalid) override {
    }
    double calcForcesAndEnergy(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy, int groups) override;
    std::map<std::string, double> getDefaultParameters() override;
    std::vector<std::string> getKernelNames() override;
    CalcCUDAForceKernel& getKernel() {
        return kernel.getAs<CalcCUDAForceKernel>();
    }

private:
    const CUDAForce& owner;
    OpenMM::Kernel kernel;
};

} // namespace CUDAForcePlugin

#endif
