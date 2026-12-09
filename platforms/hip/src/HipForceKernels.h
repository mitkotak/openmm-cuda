#ifndef OPENMM_HIP_CUDAFORCE_KERNELS_H_
#define OPENMM_HIP_CUDAFORCE_KERNELS_H_

#include "CUDAKernels.h"
#include "CUDAKernelTypes.h"
#include "openmm/hip/HipArray.h"
#include "openmm/hip/HipContext.h"
#include "openmm/Vec3.h"
#include <hip/hip_runtime.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace CUDAForcePlugin {

class CudaForceKernelRunner;

class HipCalcCUDAForceKernel : public CalcCUDAForceKernel {
public:
    HipCalcCUDAForceKernel(std::string name, const OpenMM::Platform& platform, OpenMM::HipContext& cu);
    ~HipCalcCUDAForceKernel();
    void initialize(const OpenMM::System& system, const CUDAForce& force) override;
    double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) override;
    std::string getLibraryPath() const override;
    std::vector<std::string> getOutputNames() const override;
    std::string getOutputUnits(const std::string& name) const override;
    int getOutputKind(const std::string& name) const override;
    std::vector<double> getOutput(const std::string& name) override;
    void startCapture(const std::string& name, int capacity) override;
    void stopCapture(const std::string& name) override;
    std::vector<double> drainCapture(const std::string& name) override;
    void drainLatches() override;
    std::vector<long long> getScratchBytes() const override;
    std::vector<long long> getNeighborCapacities() const override;

private:
    // A device ring of one output: control = {count, dropped, capacity}.
    struct Capture {
        int capacity = 0;
        bool active = false;
        hipDeviceptr_t ring = 0;
        hipDeviceptr_t control = 0;
    };
    // One edge list (CUDAKernelTypes.h CUDANeighborList), regrown on demand.
    struct EdgeList {
        double radius = 0.0;
        OpenMM::HipArray rowCount, rowStart, rowCursor, neighbors;
    };

    CUDAKernelArgs makeArgs(hipStream_t stream, bool includeForces, bool includeEnergy);
    void loadParameters(const std::string& path);
    void initializeNeighbors(const CUDAForce& force);
    bool buildEdgeLists(hipStream_t stream);
    bool sizeScratch(const CUDAKernelArgs& args);
    void evaluate(const CUDAKernelArgs& args, hipStream_t stream, bool includeForces);
    void invalidateGraph();
    void checkLatches();
    int outputIndex(const std::string& name) const;
    int outputBytes(int index) const;
    hipDeviceptr_t outputStage(int index);
    void packPositions(hipStream_t stream);
    void packBoxVectors(hipStream_t stream);
    void accumulateForces(hipStream_t stream);

    OpenMM::HipContext& cu;
    std::string libraryPath;
    hipFunction_t packPositionsKernel, addForcesKernel, updateBoxVectorsKernel, appendCaptureRowKernel;
    hipFunction_t visitPairsKernel, scanRowsKernel, sortRowsKernel;
    hipGraph_t cudaGraph;
    hipGraphExec_t cudaGraphExec;
    // The step graph is captured once on this private stream (OpenMM's
    // current stream is the legacy default stream, which cannot be captured)
    // and launched every step on OpenMM's own stream.
    hipStream_t cudaGraphCaptureStream;
    // The box vectors last written to the device buffer; updateBoxVectors is
    // launched only when OpenMM's box differs (NVT: once; NPT: on barostat moves).
    OpenMM::Vec3 uploadedBox[3];
    bool boxUploaded;
    OpenMM::HipArray packedPositions, boxVectors, forceScratch, energyScratch;
    // Parameters: one device allocation, a 256-byte aligned slot per tensor.
    hipDeviceptr_t parameterData;
    std::vector<std::string> parameterNames;
    std::vector<CUDAKernelParameter> parameterTable;
    // Scratch: the library's buffers, grown on demand.
    std::vector<hipDeviceptr_t> scratchBuffers;
    std::vector<void*> scratchPointers;
    std::vector<long long> scratchBytes;
    // Edge lists; built from OpenMM's neighbour list when `usesOpenMMNeighbors`, else from every block pair.
    std::vector<std::unique_ptr<EdgeList>> edgeLists;
    std::vector<CUDANeighborList> neighborTable;
    bool usesOpenMMNeighbors;
    OpenMM::HipArray edgeStatus;
    int* pinnedEdgeStatus;
    hipEvent_t edgeStatusEvent;
    // The failure latch word (CUDAKernelArgs::latch): host-mapped pinned memory.
    uint32_t* latchHost;
    hipDeviceptr_t latchDevice;
    std::vector<Capture> captures;   // one per output
    std::map<int, hipDeviceptr_t> outputStages;
    std::unique_ptr<CudaForceKernelRunner> runner;
    int numParticles;
    bool usesBoxVectors;
    bool outputIsForce;
    bool useCudaGraphs;
    bool useOpenMMInternalOrder;
    // True when OpenMM's context is mixed precision, i.e. when
    // `cu.getPosqCorrection()` is allocated and the kernel is handed the
    // compensated coordinate pair instead of single-precision posq alone.
    bool useMixedPrecision;
    bool cudaGraphCaptured;
    bool graphInvalid;
    bool initialized;
};

} // namespace CUDAForcePlugin

#endif
