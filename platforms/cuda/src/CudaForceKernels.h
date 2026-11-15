#ifndef OPENMM_CUDA_CUDAFORCE_KERNELS_H_
#define OPENMM_CUDA_CUDAFORCE_KERNELS_H_

#include "CUDAKernels.h"
#include "CUDAKernelTypes.h"
#include "openmm/cuda/CudaArray.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/Vec3.h"
#include <cuda.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace CUDAForcePlugin {

class CudaForceKernelRunner;

class CudaCalcCUDAForceKernel : public CalcCUDAForceKernel {
public:
    CudaCalcCUDAForceKernel(std::string name, const OpenMM::Platform& platform, OpenMM::CudaContext& cu);
    ~CudaCalcCUDAForceKernel();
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
        CUdeviceptr ring = 0;
        CUdeviceptr control = 0;
    };
    // One edge list (CUDAKernelTypes.h CUDANeighborList), regrown on demand.
    struct EdgeList {
        double radius = 0.0;
        OpenMM::CudaArray rowCount, rowStart, rowCursor, neighbors;
    };

    CUDAKernelArgs makeArgs(CUstream stream, bool includeForces, bool includeEnergy);
    void loadParameters(const std::string& path);
    void initializeNeighbors(const CUDAForce& force);
    bool buildEdgeLists(CUstream stream);
    bool sizeScratch(const CUDAKernelArgs& args);
    void evaluate(const CUDAKernelArgs& args, CUstream stream, bool includeForces);
    void invalidateGraph();
    void checkLatches();
    int outputIndex(const std::string& name) const;
    int outputBytes(int index) const;
    CUdeviceptr outputStage(int index);
    void packPositions(CUstream stream);
    void packBoxVectors(CUstream stream);
    void accumulateForces(CUstream stream);

    OpenMM::CudaContext& cu;
    std::string libraryPath;
    CUfunction packPositionsKernel, addForcesKernel, updateBoxVectorsKernel, appendCaptureRowKernel;
    CUfunction visitPairsKernel, scanRowsKernel, sortRowsKernel;
    CUgraph cudaGraph;
    CUgraphExec cudaGraphExec;
    // The step graph is captured once on this private stream (OpenMM's
    // current stream is the legacy default stream, which cannot be captured)
    // and launched every step on OpenMM's own stream.
    CUstream cudaGraphCaptureStream;
    // The box vectors last written to the device buffer; updateBoxVectors is
    // launched only when OpenMM's box differs (NVT: once; NPT: on barostat moves).
    OpenMM::Vec3 uploadedBox[3];
    bool boxUploaded;
    OpenMM::CudaArray packedPositions, boxVectors, forceScratch, energyScratch;
    // Parameters: one device allocation, a 256-byte aligned slot per tensor.
    CUdeviceptr parameterData;
    std::vector<std::string> parameterNames;
    std::vector<CUDAKernelParameter> parameterTable;
    // Scratch: the library's buffers, grown on demand.
    std::vector<CUdeviceptr> scratchBuffers;
    std::vector<void*> scratchPointers;
    std::vector<long long> scratchBytes;
    // Edge lists; built from OpenMM's neighbour list when `usesOpenMMNeighbors`, else from every block pair.
    std::vector<std::unique_ptr<EdgeList>> edgeLists;
    std::vector<CUDANeighborList> neighborTable;
    bool usesOpenMMNeighbors;
    OpenMM::CudaArray edgeStatus;
    int* pinnedEdgeStatus;
    CUevent edgeStatusEvent;
    // The failure latch word (CUDAKernelArgs::latch): host-mapped pinned memory.
    uint32_t* latchHost;
    CUdeviceptr latchDevice;
    std::vector<Capture> captures;   // one per output
    std::map<int, CUdeviceptr> outputStages;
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
