#ifndef OPENMM_CUDAFORCE_FORCE_H_
#define OPENMM_CUDAFORCE_FORCE_H_

#include "CUDAKernelTypes.h"
#include "internal/windowsExportCUDAForce.h"
#include "openmm/Force.h"
#include <string>

namespace CUDAForcePlugin {

class OPENMM_EXPORT_CUDAFORCE CUDAForce : public OpenMM::Force {
public:
    CUDAForce(const std::string& kernelLibraryPath, const std::string& kernelEntryPoint,
            CUDAInputLayout inputLayout, int numParticles);

    const std::string& getKernelLibraryPath() const;
    const std::string& getKernelEntryPoint() const;
    CUDAInputLayout getInputLayout() const;
    int getNumParticles() const;

    void setUsesPeriodicBoundaryConditions(bool periodic);
    bool usesPeriodicBoundaryConditions() const;

    void setOutputsForces(bool outputsForces);
    bool getOutputsForces() const;

    void setUseCudaGraphs(bool useCudaGraphs);
    bool getUseCudaGraphs() const;

    /**
     * Select OpenMM's current internal particle order for both inputs and
     * force accumulation.  This bypasses the compatibility position/force
     * permutations; the external kernel must consume openmmPosq/atomIndex and
     * accumulate into openmmForceBuffer directly.
     */
    void setUseOpenMMInternalOrder(bool useInternalOrder);
    bool getUseOpenMMInternalOrder() const;

protected:
    OpenMM::ForceImpl* createImpl() const override;

private:
    std::string kernelLibraryPath;
    std::string kernelEntryPoint;
    CUDAInputLayout inputLayout;
    int numParticles;
    bool usePeriodic;
    bool outputsForces;
    bool useCudaGraphs;
    bool useOpenMMInternalOrder;
};

} // namespace CUDAForcePlugin

#endif
