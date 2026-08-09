#include "CudaForceKernels.h"
#include "CudaForceKernelSources.h"
#include "openmm/OpenMMException.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/internal/ContextImpl.h"
#include <map>
#include <sstream>
#include <string>

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

#define CHECK_RESULT(result, prefix)                                             \
    if (result != CUDA_SUCCESS) {                                                \
        stringstream m;                                                          \
        m << prefix << ": " << cu.getErrorString(result) << " (" << result << ")"\
          << " at " << __FILE__ << ":" << __LINE__;                             \
        throw OpenMMException(m.str());                                          \
    }

CudaCalcCUDAForceKernel::CudaCalcCUDAForceKernel(string name, const Platform& platform, CudaContext& cu) :
        CalcCUDAForceKernel(name, platform), cu(cu),
        userModule(nullptr),
        packPositionsKernel(nullptr), addForcesKernel(nullptr), updateBoxVectorsKernel(nullptr),
        numParticles(0), usesBoxVectors(false), initialized(false) {
}

void CudaCalcCUDAForceKernel::initialize(const System& system, const CUDAForce& force) {
    if (cu.getNumContexts() != 1)
        throw OpenMMException("CUDAForce CUDA backend currently supports only a single CUDA device");
    if (cu.getUseDoublePrecision())
        throw OpenMMException("CUDAForce CUDA backend currently supports only single or mixed precision OpenMM contexts");

    numParticles = system.getNumParticles();
    if (force.getNumParticles() != 0 && force.getNumParticles() != numParticles)
        throw OpenMMException("CUDAForce: numParticles does not match the System");
    usesBoxVectors = force.usesPeriodicBoundaryConditions();
    if (numParticles <= 0)
        throw OpenMMException("CUDAForce: System must contain particles");

    ContextSelector selector(cu);
    map<string, string> defines;
    CUmodule program = cu.createModule(CudaForceKernelSources::cudaForce, defines);
    packPositionsKernel = cu.getKernel(program, "packPositions");
    addForcesKernel = cu.getKernel(program, "addForces");
    updateBoxVectorsKernel = cu.getKernel(program, "updateBoxVectors");

    userModule = cu.createModule(force.getModuleSource(), defines);
    userKernelLaunches = force.getKernels();
    userKernels.clear();
    userKernels.reserve(userKernelLaunches.size());
    for (const CUDAForceKernel& launch : userKernelLaunches)
        userKernels.push_back(cu.getKernel(userModule, launch.getName()));

    packedPositions.initialize(cu, 3*numParticles, sizeof(float), "cudaForcePackedPositions");
    boxVectors.initialize(cu, 9, sizeof(float), "cudaForceBoxVectors");
    forceScratch.initialize(cu, 3*numParticles, sizeof(float), "cudaForceScratch");

    initialized = true;
}

void CudaCalcCUDAForceKernel::packPositions() {
    CUdeviceptr packedPointer = packedPositions.getDevicePointer();
    CUdeviceptr posqPointer = cu.getPosq().getDevicePointer();
    CUdeviceptr atomIndexPointer = cu.getAtomIndexArray().getDevicePointer();
    void* packed = reinterpret_cast<void*>(packedPointer);
    void* posq = reinterpret_cast<void*>(posqPointer);
    void* atomIndex = reinterpret_cast<void*>(atomIndexPointer);
    void* args[] = {&packed,
                    &posq,
                    &atomIndex,
                    &numParticles};
    cu.executeKernel(packPositionsKernel, args, numParticles);
}

void CudaCalcCUDAForceKernel::packBoxVectors() {
    CUdeviceptr outputPointer = boxVectors.getDevicePointer();
    void* output = reinterpret_cast<void*>(outputPointer);
    void* args[] = {&output,
                    cu.getPeriodicBoxVecXPointer(),
                    cu.getPeriodicBoxVecYPointer(),
                    cu.getPeriodicBoxVecZPointer()};
    CHECK_RESULT(cuLaunchKernel(updateBoxVectorsKernel, 1, 1, 1, 1, 1, 1, 0,
            cu.getCurrentStream(), args, nullptr),
            "Failed to launch CUDAForce box vector packing kernel");
}

void CudaCalcCUDAForceKernel::clearForceScratch() {
    CHECK_RESULT(cuMemsetD32Async(forceScratch.getDevicePointer(), 0,
            static_cast<size_t>(3*numParticles), cu.getCurrentStream()),
            "Failed to clear CUDAForce force scratch");
}

void CudaCalcCUDAForceKernel::accumulateCUDAForces(CUdeviceptr forcePointer) {
    int paddedNumAtoms = cu.getPaddedNumAtoms();
    CUdeviceptr forceBufferPointer = cu.getForce().getDevicePointer();
    CUdeviceptr atomIndexPointer = cu.getAtomIndexArray().getDevicePointer();
    void* forces = reinterpret_cast<void*>(forcePointer);
    void* forceBuffer = reinterpret_cast<void*>(forceBufferPointer);
    void* atomIndex = reinterpret_cast<void*>(atomIndexPointer);
    void* args[] = {&forces,
                    &forceBuffer,
                    &atomIndex,
                    &numParticles,
                    &paddedNumAtoms};
    cu.executeKernel(addForcesKernel, args, numParticles);
}

double CudaCalcCUDAForceKernel::execute(ContextImpl& context, bool includeForces) {
    (void) context;
    if (!initialized)
        throw OpenMMException("CUDAForce CUDA backend has not been initialized");

    ContextSelector selector(cu);
    if (!includeForces)
        return 0.0;

    CUstream openmmStream = cu.getCurrentStream();

    packPositions();
    if (usesBoxVectors)
        packBoxVectors();
    clearForceScratch();

    void* positions = reinterpret_cast<void*>(packedPositions.getDevicePointer());
    void* box = reinterpret_cast<void*>(boxVectors.getDevicePointer());
    void* forces = reinterpret_cast<void*>(forceScratch.getDevicePointer());
    int includeForcesFlag = includeForces ? 1 : 0;
    int usesBoxFlag = usesBoxVectors ? 1 : 0;
    void* args[] = {
        &positions,
        &box,
        &forces,
        &numParticles,
        &includeForcesFlag,
        &usesBoxFlag,
    };

    for (size_t i = 0; i < userKernels.size(); i++) {
        const CUDAForceKernel& launch = userKernelLaunches[i];
        stringstream prefix;
        prefix << "Failed to launch CUDAForce kernel '" << launch.getName() << "'";
        CHECK_RESULT(cuLaunchKernel(userKernels[i],
                launch.getGridDimX(), launch.getGridDimY(), launch.getGridDimZ(),
                launch.getBlockDimX(), launch.getBlockDimY(), launch.getBlockDimZ(),
                launch.getSharedMemBytes(), openmmStream, args, nullptr),
                prefix.str());
    }

    accumulateCUDAForces(forceScratch.getDevicePointer());
    return 0.0;
}
