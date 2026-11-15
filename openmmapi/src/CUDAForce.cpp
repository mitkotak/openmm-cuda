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
        kernelLibraryPath(kernelLibraryPath), kernelEntryPoint(kernelEntryPoint), builder(nullptr),
        inputLayout(inputLayout), numParticles(numParticles), usePeriodic(false),
        outputsForces(true), useCudaGraphs(false), useOpenMMInternalOrder(false) {
    validateContract(kernelEntryPoint, inputLayout, numParticles);
}

CUDAForce::CUDAForce(CUDAKernelBuilder* builder, const string& kernelEntryPoint,
        CUDAInputLayout inputLayout, int numParticles) :
        kernelEntryPoint(kernelEntryPoint), builder(builder),
        inputLayout(inputLayout), numParticles(numParticles), usePeriodic(false),
        outputsForces(true), useCudaGraphs(false), useOpenMMInternalOrder(false) {
    if (builder == nullptr)
        throw OpenMMException("CUDAForce: builder must not be null");
    validateContract(kernelEntryPoint, inputLayout, numParticles);
}

const string& CUDAForce::getKernelLibraryPath() const {
    return kernelLibraryPath;
}

const string& CUDAForce::getKernelEntryPoint() const {
    return kernelEntryPoint;
}

CUDAKernelBuilder* CUDAForce::getKernelBuilder() const {
    return builder;
}

CUDAInputLayout CUDAForce::getInputLayout() const {
    return inputLayout;
}

int CUDAForce::getNumParticles() const {
    return numParticles;
}

void CUDAForce::setParametersFile(const string& path) {
    parametersFile = path;
}

const string& CUDAForce::getParametersFile() const {
    return parametersFile;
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

// Force::getImplInContext is non-const only.
CalcCUDAForceKernel& CUDAForce::kernelIn(Context& context) const {
    return dynamic_cast<CUDAForceImpl&>(const_cast<CUDAForce*>(this)->getImplInContext(context)).getKernel();
}

#define KERNEL kernelIn(context)

string CUDAForce::getKernelLibraryPathInContext(Context& context) const {
    return KERNEL.getLibraryPath();
}

vector<string> CUDAForce::getOutputNames(Context& context) const {
    return KERNEL.getOutputNames();
}

string CUDAForce::getOutputUnits(Context& context, const string& name) const {
    return KERNEL.getOutputUnits(name);
}

int CUDAForce::getOutputKind(Context& context, const string& name) const {
    return KERNEL.getOutputKind(name);
}

vector<double> CUDAForce::getOutput(Context& context, const string& name) const {
    return KERNEL.getOutput(name);
}

void CUDAForce::startCapture(Context& context, const string& name, int capacity) const {
    KERNEL.startCapture(name, capacity);
}

void CUDAForce::stopCapture(Context& context, const string& name) const {
    KERNEL.stopCapture(name);
}

vector<double> CUDAForce::drainCapture(Context& context, const string& name) const {
    return KERNEL.drainCapture(name);
}

void CUDAForce::drainLatches(Context& context) const {
    KERNEL.drainLatches();
}

vector<long long> CUDAForce::getScratchBytes(Context& context) const {
    return KERNEL.getScratchBytes();
}

vector<long long> CUDAForce::getNeighborCapacities(Context& context) const {
    return KERNEL.getNeighborCapacities();
}
