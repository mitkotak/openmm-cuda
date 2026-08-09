#ifndef OPENMM_CUDAFORCE_FORCE_H_
#define OPENMM_CUDAFORCE_FORCE_H_

#include "internal/windowsExportCUDAForce.h"
#include "openmm/Force.h"
#include <string>
#include <vector>

namespace CUDAForcePlugin {

/**
 * One pipeline stage: symbol name plus the cuLaunchKernel geometry the user
 * wants. CUDAForce does not invent defaults for these fields.
 */
class OPENMM_EXPORT_CUDAFORCE CUDAForceKernel {
public:
    CUDAForceKernel();
    CUDAForceKernel(const std::string& name,
            int gridDimX, int gridDimY, int gridDimZ,
            int blockDimX, int blockDimY, int blockDimZ,
            int sharedMemBytes);

    const std::string& getName() const;
    int getGridDimX() const;
    int getGridDimY() const;
    int getGridDimZ() const;
    int getBlockDimX() const;
    int getBlockDimY() const;
    int getBlockDimZ() const;
    int getSharedMemBytes() const;

private:
    std::string name;
    int gridDimX, gridDimY, gridDimZ;
    int blockDimX, blockDimY, blockDimZ;
    int sharedMemBytes;
};

class OPENMM_EXPORT_CUDAFORCE CUDAForce : public OpenMM::Force {
public:
    CUDAForce(const std::string& moduleSource,
            const std::vector<CUDAForceKernel>& kernels, int numParticles);

    const std::string& getModuleSource() const;
    const std::vector<CUDAForceKernel>& getKernels() const;
    int getNumParticles() const;

    void setUsesPeriodicBoundaryConditions(bool periodic);
    bool usesPeriodicBoundaryConditions() const;

protected:
    OpenMM::ForceImpl* createImpl() const override;

private:
    std::string moduleSource;
    std::vector<CUDAForceKernel> kernels;
    int numParticles;
    bool usePeriodic;
};

} // namespace CUDAForcePlugin

#endif
