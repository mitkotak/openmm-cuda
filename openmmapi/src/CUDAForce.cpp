#include "CUDAForce.h"
#include "internal/CUDAForceImpl.h"
#include "openmm/OpenMMException.h"
#include <string>

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

static void validateContract(const string& kernelEntryPoint, CUDAInputLayout inputLayout, int numParticles) {
    if (kernelEntryPoint.empty())
        throw OpenMMException("CUDAForce: kernelEntryPoint must not be empty");
    if (numParticles < 0)
        throw OpenMMException("CUDAForce: numParticles must be nonnegative");
    if (inputLayout != CUDAInputLayoutPositions &&
            inputLayout != CUDAInputLayoutPositionsBoxVectors)
        throw OpenMMException("CUDAForce: unknown input layout");
}

CUDAForce::CUDAForce(const string& kernelLibraryPath, const string& kernelEntryPoint,
        CUDAInputLayout inputLayout, int numParticles) :
        kernelLibraryPath(kernelLibraryPath), kernelEntryPoint(kernelEntryPoint),
        inputLayout(inputLayout), numParticles(numParticles), usePeriodic(false),
        outputsForces(true), useCudaGraphs(false), useOpenMMInternalOrder(false) {
    validateContract(kernelEntryPoint, inputLayout, numParticles);
}

const string& CUDAForce::getKernelLibraryPath() const {
    return kernelLibraryPath;
}

const string& CUDAForce::getKernelEntryPoint() const {
    return kernelEntryPoint;
}

CUDAInputLayout CUDAForce::getInputLayout() const {
    return inputLayout;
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

void CUDAForce::setOutputsForces(bool outputsForces) {
    this->outputsForces = outputsForces;
}

bool CUDAForce::getOutputsForces() const {
    return outputsForces;
}

void CUDAForce::setUseCudaGraphs(bool useCudaGraphs) {
    this->useCudaGraphs = useCudaGraphs;
}

bool CUDAForce::getUseCudaGraphs() const {
    return useCudaGraphs;
}

void CUDAForce::setUseOpenMMInternalOrder(bool useInternalOrder) {
    useOpenMMInternalOrder = useInternalOrder;
}

bool CUDAForce::getUseOpenMMInternalOrder() const {
    return useOpenMMInternalOrder;
}
