#include "CUDAForce.h"
#include "internal/CUDAForceImpl.h"
#include "openmm/OpenMMException.h"
#include <string>
#include <vector>

using namespace CUDAForcePlugin;
using namespace OpenMM;

CUDAForceKernel::CUDAForceKernel() :
        gridDimX(0), gridDimY(0), gridDimZ(0),
        blockDimX(0), blockDimY(0), blockDimZ(0),
        sharedMemBytes(0) {
}

CUDAForceKernel::CUDAForceKernel(const std::string& name,
        int gridDimX, int gridDimY, int gridDimZ,
        int blockDimX, int blockDimY, int blockDimZ,
        int sharedMemBytes) :
        name(name),
        gridDimX(gridDimX), gridDimY(gridDimY), gridDimZ(gridDimZ),
        blockDimX(blockDimX), blockDimY(blockDimY), blockDimZ(blockDimZ),
        sharedMemBytes(sharedMemBytes) {
}

const std::string& CUDAForceKernel::getName() const {
    return name;
}

int CUDAForceKernel::getGridDimX() const {
    return gridDimX;
}

int CUDAForceKernel::getGridDimY() const {
    return gridDimY;
}

int CUDAForceKernel::getGridDimZ() const {
    return gridDimZ;
}

int CUDAForceKernel::getBlockDimX() const {
    return blockDimX;
}

int CUDAForceKernel::getBlockDimY() const {
    return blockDimY;
}

int CUDAForceKernel::getBlockDimZ() const {
    return blockDimZ;
}

int CUDAForceKernel::getSharedMemBytes() const {
    return sharedMemBytes;
}

static void validateKernel(const CUDAForceKernel& kernel) {
    if (kernel.getName().empty())
        throw OpenMMException("CUDAForce: kernel name must not be empty");
    if (kernel.getGridDimX() <= 0 || kernel.getGridDimY() <= 0 || kernel.getGridDimZ() <= 0)
        throw OpenMMException("CUDAForce: grid dimensions must be positive");
    if (kernel.getBlockDimX() <= 0 || kernel.getBlockDimY() <= 0 || kernel.getBlockDimZ() <= 0)
        throw OpenMMException("CUDAForce: block dimensions must be positive");
    if (kernel.getSharedMemBytes() < 0)
        throw OpenMMException("CUDAForce: sharedMemBytes must be nonnegative");
}

CUDAForce::CUDAForce(const std::string& moduleSource,
        const std::vector<CUDAForceKernel>& kernels, int numParticles) :
        moduleSource(moduleSource), kernels(kernels),
        numParticles(numParticles), usePeriodic(false) {
    if (moduleSource.empty())
        throw OpenMMException("CUDAForce: moduleSource must not be empty");
    if (kernels.empty())
        throw OpenMMException("CUDAForce: kernels must not be empty");
    for (const CUDAForceKernel& kernel : kernels)
        validateKernel(kernel);
    if (numParticles < 0)
        throw OpenMMException("CUDAForce: numParticles must be nonnegative");
}

const std::string& CUDAForce::getModuleSource() const {
    return moduleSource;
}

const std::vector<CUDAForceKernel>& CUDAForce::getKernels() const {
    return kernels;
}

int CUDAForce::getNumParticles() const {
    return numParticles;
}

ForceImpl* CUDAForce::createImpl() const {
    return new CUDAForceImpl(*this);
}

void CUDAForce::setUsesPeriodicBoundaryConditions(bool periodic) {
    usePeriodic = periodic;
}

bool CUDAForce::usesPeriodicBoundaryConditions() const {
    return usePeriodic;
}
