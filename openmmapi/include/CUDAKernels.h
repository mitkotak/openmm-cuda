#ifndef OPENMM_CUDAFORCE_KERNELS_H_
#define OPENMM_CUDAFORCE_KERNELS_H_

#include "CUDAForce.h"
#include "openmm/KernelImpl.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include <string>
#include <vector>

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
    virtual std::string getLibraryPath() const = 0;
    virtual std::vector<std::string> getOutputNames() const = 0;
    virtual std::string getOutputUnits(const std::string& name) const = 0;
    virtual int getOutputKind(const std::string& name) const = 0;
    virtual std::vector<double> getOutput(const std::string& name) = 0;
    virtual void startCapture(const std::string& name, int capacity) = 0;
    virtual void stopCapture(const std::string& name) = 0;
    virtual std::vector<double> drainCapture(const std::string& name) = 0;
    virtual void drainLatches() = 0;
    virtual std::vector<long long> getScratchBytes() const = 0;
    virtual std::vector<long long> getNeighborCapacities() const = 0;
};

} // namespace CUDAForcePlugin

#endif
