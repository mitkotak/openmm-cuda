#ifndef OPENMM_CUDA_CUDAFORCE_KERNELS_H_
#define OPENMM_CUDA_CUDAFORCE_KERNELS_H_

#include "CUDAForce.h"
#include "CUDAKernels.h"
#include "openmm/cuda/CudaArray.h"
#include "openmm/cuda/CudaContext.h"
#include <cuda.h>
#include <vector>

namespace CUDAForcePlugin {

class CudaCalcCUDAForceKernel : public CalcCUDAForceKernel {
public:
    CudaCalcCUDAForceKernel(std::string name, const OpenMM::Platform& platform, OpenMM::CudaContext& cu);
    void initialize(const OpenMM::System& system, const CUDAForce& force) override;
    double execute(OpenMM::ContextImpl& context, bool includeForces) override;

private:
    void packPositions();
    void packBoxVectors();
    void clearForceScratch();
    void accumulateCUDAForces(CUdeviceptr forcePointer);

    OpenMM::CudaContext& cu;
    CUmodule userModule;
    std::vector<CUfunction> userKernels;
    std::vector<CUDAForceKernel> userKernelLaunches;
    CUfunction packPositionsKernel;
    CUfunction addForcesKernel;
    CUfunction updateBoxVectorsKernel;
    OpenMM::CudaArray packedPositions;
    OpenMM::CudaArray boxVectors;
    OpenMM::CudaArray forceScratch;
    int numParticles;
    bool usesBoxVectors;
    bool initialized;
};

} // namespace CUDAForcePlugin

#endif
