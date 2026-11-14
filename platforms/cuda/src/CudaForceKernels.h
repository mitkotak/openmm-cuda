#ifndef OPENMM_CUDA_CUDAFORCE_KERNELS_H_
#define OPENMM_CUDA_CUDAFORCE_KERNELS_H_

#include "CUDAKernels.h"
#include "CUDAKernelTypes.h"
#include "openmm/cuda/CudaArray.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/Vec3.h"
#include <cuda.h>
#include <memory>
#include <string>

namespace CUDAForcePlugin {

class CudaForceKernelRunner;

class CudaCalcCUDAForceKernel : public CalcCUDAForceKernel {
public:
    CudaCalcCUDAForceKernel(std::string name, const OpenMM::Platform& platform, OpenMM::CudaContext& cu);
    ~CudaCalcCUDAForceKernel();
    void initialize(const OpenMM::System& system, const CUDAForce& force) override;
    double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) override;

private:
    void packPositions(CUstream stream);
    void packBoxVectors(CUstream stream);
    void accumulateCUDAForces(CUdeviceptr forcePointer, CUstream stream);
    void executeForceOnlyCudaGraph(CUstream stream, CUDAKernelArgs& args);
    double copyEnergyToHost(CUstream stream);
    void startTiming(CUstream stream);
    void stopTiming(CUstream stream, double& accumulatorMs, const char* label);
    void reportTiming() const;

    OpenMM::CudaContext& cu;
    CUfunction packPositionsKernel;
    CUfunction addForcesKernel;
    CUfunction updateBoxVectorsKernel;
    CUevent timingStartEvent;
    CUevent timingStopEvent;
    CUgraph cudaGraph;
    CUgraphExec cudaGraphExec;
    // PDL track item 3: the step graph is captured once on this private
    // stream (OpenMM's current stream is the legacy default stream, which
    // cannot be captured) and launched every step on OpenMM's own stream.
    CUstream cudaGraphCaptureStream;
    // PDL track item 3 (2026-09-18, README_pdl.md): the box vectors last
    // written to the device buffer; updateBoxVectors is launched only when
    // OpenMM's box differs (NVT: once; NPT: on barostat moves).
    OpenMM::Vec3 uploadedBox[3];
    bool boxUploaded;
    OpenMM::CudaArray packedPositions;
    OpenMM::CudaArray boxVectors;
    OpenMM::CudaArray forceScratch;
    OpenMM::CudaArray energyScratch;
    std::unique_ptr<CudaForceKernelRunner> runner;
    int numParticles;
    bool usesBoxVectors;
    bool outputIsForce;
    bool useCudaGraphs;
    bool useOpenMMInternalOrder;
    // ABI 3 (2026-09-22): true when OpenMM's context is mixed precision, i.e.
    // when `cu.getPosqCorrection()` is allocated and the kernel is handed the
    // compensated coordinate pair instead of single-precision posq alone.
    bool useMixedPrecision;
    bool cudaGraphCaptured;
    bool initialized;
    bool timingEnabled;
    mutable bool timingReported;
    long long timingCalls;
    double timingPackPositionsMs;
    double timingPackBoxVectorsMs;
    double timingCUDAForceEntrypointMs;
    double timingAccumulateForcesMs;
    double timingCopyEnergyMs;
    double timingCudaGraphMs;
};

} // namespace CUDAForcePlugin

#endif
