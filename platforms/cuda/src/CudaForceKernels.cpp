#include "CudaForceKernels.h"
#include "CudaForceKernelRunner.h"
#include "CUDAForceKernelSources.h"
#include "openmm/OpenMMException.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/internal/ContextImpl.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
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
        packPositionsKernel(nullptr), addForcesKernel(nullptr), updateBoxVectorsKernel(nullptr),
        timingStartEvent(nullptr), timingStopEvent(nullptr),
        cudaGraph(nullptr), cudaGraphExec(nullptr), cudaGraphCaptureStream(nullptr),
        boxUploaded(false),
        numParticles(0),
        usesBoxVectors(false), outputIsForce(true), useCudaGraphs(false), useOpenMMInternalOrder(false), useMixedPrecision(false), cudaGraphCaptured(false), initialized(false),
        timingEnabled(false), timingReported(false), timingCalls(0),
        timingPackPositionsMs(0.0), timingPackBoxVectorsMs(0.0),
        timingCUDAForceEntrypointMs(0.0), timingAccumulateForcesMs(0.0),
        timingCopyEnergyMs(0.0), timingCudaGraphMs(0.0) {
}

CudaCalcCUDAForceKernel::~CudaCalcCUDAForceKernel() {
    if (initialized) {
        ContextSelector selector(cu);
        if (timingEnabled)
            reportTiming();
        if (cudaGraphExec != nullptr)
            cuGraphExecDestroy(cudaGraphExec);
        if (cudaGraph != nullptr)
            cuGraphDestroy(cudaGraph);
        if (cudaGraphCaptureStream != nullptr)
            cuStreamDestroy(cudaGraphCaptureStream);
        if (timingStartEvent != nullptr)
            cuEventDestroy(timingStartEvent);
        if (timingStopEvent != nullptr)
            cuEventDestroy(timingStopEvent);
    }
}

void CudaCalcCUDAForceKernel::initialize(const System& system, const CUDAForce& force) {
    if (cu.getNumContexts() != 1)
        throw OpenMMException("CUDAForce CUDA backend currently supports only a single CUDA device");
    // Precision.  All three OpenMM modes are handled explicitly; there is no
    // fourth, silent one.
    //
    //  double  -- refused.  The generated kernel is float32 throughout (the
    //             adapter asserts args->realSize == 4), so a double context
    //             has no path here at all.
    //  mixed   -- SUPPORTED, and it now means something.  OpenMM keeps the low
    //             bits of every position in `posqCorrection` so that
    //             posq + posqCorrection is the position to ~48 bits (developer
    //             guide, "Numerical Precision").  OpenMM's own force kernels
    //             deliberately ignore that array -- "the positions are still
    //             stored in single precision to avoid adding overhead to the
    //             force calculations" -- and so did this plugin until ABI 3,
    //             which is why a mixed context used to be indistinguishable
    //             from a single one.  The pointer below is what makes the
    //             choice real; the sanctioned in-tree pattern for consuming it
    //             in a pair kernel is OpenMM's own
    //             platforms/common/src/kernels/dpd.cc (reconstruct both
    //             endpoints in `mixed`, subtract in `mixed`, narrow the
    //             DIFFERENCE to `real`), which is what the generated kernel
    //             does at its one dx site.
    //  single  -- SUPPORTED, unchanged.  `posqCorrection` is never allocated
    //             in this mode (CudaContext.cpp only initializes it inside the
    //             mixed branch), so the pointer is null and the kernel takes
    //             its uncompensated path.  There is nothing to recover: the
    //             coordinate is already damaged before the kernel sees it.
    if (cu.getUseDoublePrecision())
        throw OpenMMException("CUDAForce CUDA backend does not support double-precision OpenMM contexts; "
                              "use Precision 'single' or 'mixed' (mixed additionally feeds the kernel "
                              "OpenMM's posqCorrection low-order coordinate bits)");
    useMixedPrecision = cu.getUseMixedPrecision();
    if (useMixedPrecision && !cu.getPosqCorrection().isInitialized())
        throw OpenMMException("CUDAForce CUDA backend: the OpenMM context reports mixed precision but "
                              "posqCorrection is not allocated; refusing to run rather than silently "
                              "computing forces from single-precision coordinates");

    numParticles = system.getNumParticles();
    if (force.getNumParticles() != 0 && force.getNumParticles() != numParticles)
        throw OpenMMException("CUDAForce: numParticles does not match the System");
    usesBoxVectors = (force.getInputLayout() == CUDAInputLayoutPositionsBoxVectors);
    outputIsForce = force.getOutputsForces();
    useCudaGraphs = force.getUseCudaGraphs();
    useOpenMMInternalOrder = force.getUseOpenMMInternalOrder();
    if (useOpenMMInternalOrder && !outputIsForce)
        throw OpenMMException("CUDAForce internal-order mode requires force output semantics");

    ContextSelector selector(cu);
    // PDL track item 3 (2026-09-18): the step graph is launched on OpenMM's
    // own stream every step (no before / after event pair, no cross-stream
    // handoff); it is captured once on this private stream because OpenMM's
    // current stream is the legacy default stream (capture unsupported).
    if (useCudaGraphs)
        CHECK_RESULT(cuStreamCreate(&cudaGraphCaptureStream, CU_STREAM_NON_BLOCKING),
                "Failed to create CUDAForce CUDA graph capture stream");

    map<string, string> defines;
    CUmodule program = cu.createModule(CUDAForceKernelSources::cudaForce, defines);
    packPositionsKernel = cu.getKernel(program, "packPositions");
    addForcesKernel = cu.getKernel(program, "addForces");
    updateBoxVectorsKernel = cu.getKernel(program, "updateBoxVectors");

    int elementSize = (cu.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    packedPositions.initialize(cu, 3*numParticles, elementSize, "cuda_forcePackedPositions");
    boxVectors.initialize(cu, 9, elementSize, "cuda_forceBoxVectors");
    forceScratch.initialize(cu, 3*numParticles, elementSize, "cudaForceScratch");
    energyScratch.initialize(cu, 1, elementSize, "cuda_forceEnergyScratch");

    const char* timingEnv = getenv("OPENMM_CUDAFORCE_TIMING");
    if (timingEnv != nullptr && strcmp(timingEnv, "0") != 0 && strcmp(timingEnv, "false") != 0 &&
            strcmp(timingEnv, "False") != 0 && strcmp(timingEnv, "FALSE") != 0) {
        timingEnabled = true;
        CHECK_RESULT(cuEventCreate(&timingStartEvent, CU_EVENT_DEFAULT),
                "Failed to create CUDAForce timing start event");
        CHECK_RESULT(cuEventCreate(&timingStopEvent, CU_EVENT_DEFAULT),
                "Failed to create CUDAForce timing stop event");
    }

    runner = std::make_unique<CudaForceKernelRunner>(
            force.getKernelLibraryPath(), force.getKernelEntryPoint());
    initialized = true;
}

void CudaCalcCUDAForceKernel::packPositions(CUstream stream) {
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
    const int blockSize = 256;
    int gridSize = (numParticles+blockSize-1)/blockSize;
    CHECK_RESULT(cuLaunchKernel(packPositionsKernel, gridSize, 1, 1, blockSize, 1, 1, 0, stream, args, nullptr),
            "Failed to launch CUDAForce position packing kernel");
}

void CudaCalcCUDAForceKernel::packBoxVectors(CUstream stream) {
    // PDL track item 3: the box is a by-value kernel argument on the host side
    // (OpenMM keeps it in host memory), so it cannot live inside the captured
    // graph; instead the device buffer is refreshed only when the box changed
    // since the last upload (a 9-double compare per step).  The pipeline's
    // first node reads the buffer (ani_charge_pipeline_set_box_source).
    Vec3 box[3];
    cu.getPeriodicBoxVectors(box[0], box[1], box[2]);
    if (boxUploaded && box[0] == uploadedBox[0] && box[1] == uploadedBox[1] && box[2] == uploadedBox[2])
        return;
    uploadedBox[0] = box[0];
    uploadedBox[1] = box[1];
    uploadedBox[2] = box[2];
    boxUploaded = true;
    CUdeviceptr outputPointer = boxVectors.getDevicePointer();
    void* output = reinterpret_cast<void*>(outputPointer);
    void* args[] = {&output,
                    cu.getPeriodicBoxVecXPointer(),
                    cu.getPeriodicBoxVecYPointer(),
                    cu.getPeriodicBoxVecZPointer()};
    CHECK_RESULT(cuLaunchKernel(updateBoxVectorsKernel, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr),
            "Failed to launch CUDAForce box vector packing kernel");
}

void CudaCalcCUDAForceKernel::accumulateCUDAForces(CUdeviceptr forcePointer, CUstream stream) {
    int paddedNumAtoms = cu.getPaddedNumAtoms();
    int forceSign = (outputIsForce ? 1 : -1);
    CUdeviceptr forceBufferPointer = cu.getForce().getDevicePointer();
    CUdeviceptr atomIndexPointer = cu.getAtomIndexArray().getDevicePointer();
    void* forces = reinterpret_cast<void*>(forcePointer);
    void* forceBuffer = reinterpret_cast<void*>(forceBufferPointer);
    void* atomIndex = reinterpret_cast<void*>(atomIndexPointer);
    void* args[] = {&forces,
                    &forceBuffer,
                    &atomIndex,
                    &numParticles,
                    &paddedNumAtoms,
                    &forceSign};
    const int blockSize = 256;
    int gridSize = (numParticles+blockSize-1)/blockSize;
    CHECK_RESULT(cuLaunchKernel(addForcesKernel, gridSize, 1, 1, blockSize, 1, 1, 0, stream, args, nullptr),
            "Failed to launch CUDAForce force accumulation kernel");
}

double CudaCalcCUDAForceKernel::copyEnergyToHost(CUstream stream) {
    float energy = 0.0f;
    CHECK_RESULT(cuMemcpyDtoHAsync(&energy, energyScratch.getDevicePointer(), sizeof(float), stream),
            "Failed to copy CUDAForce energy to host");
    CHECK_RESULT(cuStreamSynchronize(stream),
            "Failed to synchronize CUDAForce energy copy");
    return static_cast<double>(energy);
}

void CudaCalcCUDAForceKernel::startTiming(CUstream stream) {
    if (!timingEnabled)
        return;
    CHECK_RESULT(cuEventRecord(timingStartEvent, stream),
            "Failed to record CUDAForce timing start event");
}

void CudaCalcCUDAForceKernel::stopTiming(CUstream stream, double& accumulatorMs, const char* label) {
    if (!timingEnabled)
        return;
    string prefix = string("Failed to record CUDAForce timing stop event for ") + label;
    CHECK_RESULT(cuEventRecord(timingStopEvent, stream), prefix);
    prefix = string("Failed to synchronize CUDAForce timing stop event for ") + label;
    CHECK_RESULT(cuEventSynchronize(timingStopEvent), prefix);
    float elapsedMs = 0.0f;
    prefix = string("Failed to compute CUDAForce timing elapsed time for ") + label;
    CHECK_RESULT(cuEventElapsedTime(&elapsedMs, timingStartEvent, timingStopEvent), prefix);
    accumulatorMs += static_cast<double>(elapsedMs);
}

void CudaCalcCUDAForceKernel::reportTiming() const {
    if (!timingEnabled || timingReported)
        return;
    timingReported = true;
    double totalMs = timingPackPositionsMs + timingPackBoxVectorsMs + timingCUDAForceEntrypointMs +
            timingAccumulateForcesMs + timingCopyEnergyMs + timingCudaGraphMs;
    double averageMs = timingCalls > 0 ? totalMs/static_cast<double>(timingCalls) : 0.0;
    cerr << "OPENMM_CUDAFORCE_TIMING_JSON={"
         << "\"calls\":" << timingCalls
         << ",\"pack_positions_ms\":" << timingPackPositionsMs
         << ",\"pack_box_vectors_ms\":" << timingPackBoxVectorsMs
         << ",\"cuda_force_entrypoint_ms\":" << timingCUDAForceEntrypointMs
         << ",\"accumulate_forces_ms\":" << timingAccumulateForcesMs
         << ",\"copy_energy_ms\":" << timingCopyEnergyMs
         << ",\"cuda_graph_ms\":" << timingCudaGraphMs
         << ",\"total_measured_ms\":" << totalMs
         << ",\"avg_total_measured_ms\":" << averageMs
         << "}" << endl;
}

void CudaCalcCUDAForceKernel::executeForceOnlyCudaGraph(CUstream stream, CUDAKernelArgs& args) {
    // PDL track item 3: the per-step handoff is one cuGraphLaunch on OpenMM's
    // current stream (the pack launches and the runner's prepare go to the
    // same stream ahead of it).  The one-time capture uses the private
    // capture stream: a graph exec is stream-agnostic, and the runner only
    // launches on args.stream, so the captured graph is exactly the former
    // side-stream graph.
    runner->preload();
    if (!useOpenMMInternalOrder)
        packPositions(stream);
    if (usesBoxVectors)
        packBoxVectors(stream);
    const bool graphInvalidated = runner->prepare(args);
    if (graphInvalidated && cudaGraphCaptured) {
        CHECK_RESULT(cuGraphExecDestroy(cudaGraphExec),
                "Failed to destroy invalidated CUDAForce CUDA graph executable");
        CHECK_RESULT(cuGraphDestroy(cudaGraph),
                "Failed to destroy invalidated CUDAForce CUDA graph");
        cudaGraphExec = nullptr;
        cudaGraph = nullptr;
        cudaGraphCaptured = false;
    }
    if (!cudaGraphCaptured) {
        args.stream = reinterpret_cast<void*>(cudaGraphCaptureStream);
        CHECK_RESULT(cuStreamBeginCapture(cudaGraphCaptureStream, CU_STREAM_CAPTURE_MODE_GLOBAL),
                "Failed to begin CUDAForce CUDA graph capture");
        runner->execute(args);
        if (!useOpenMMInternalOrder)
            accumulateCUDAForces(forceScratch.getDevicePointer(), cudaGraphCaptureStream);
        CHECK_RESULT(cuStreamEndCapture(cudaGraphCaptureStream, &cudaGraph),
                "Failed to end CUDAForce CUDA graph capture");
        args.stream = reinterpret_cast<void*>(stream);
        CHECK_RESULT(cuGraphInstantiate(&cudaGraphExec, cudaGraph, 0),
                "Failed to instantiate CUDAForce CUDA graph");
        cudaGraphCaptured = true;
    }
    CHECK_RESULT(cuGraphLaunch(cudaGraphExec, stream),
            "Failed to launch CUDAForce CUDA graph");
}

double CudaCalcCUDAForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    if (!initialized)
        throw OpenMMException("CUDAForce CUDA backend has not been initialized");

    ContextSelector selector(cu);
    if (!includeForces && !includeEnergy)
        return 0.0;

    CUstream openmmStream = cu.getCurrentStream();
    if (timingEnabled)
        timingCalls += 1;

    CUDAKernelArgs args;
    args.openmmPosq = reinterpret_cast<void*>(cu.getPosq().getDevicePointer());
    // ABI 3.  Null in single precision: `posqCorrection` is a default-
    // constructed CudaArray there (pointer 0, isInitialized() false), so the
    // kernel sees NULL and degrades to the uncompensated path.  Never call
    // getSize() on it outside mixed precision -- its size fields are
    // uninitialized.
    args.openmmPosqCorrection = useMixedPrecision
            ? reinterpret_cast<void*>(cu.getPosqCorrection().getDevicePointer())
            : nullptr;
    args.openmmForceBuffer = reinterpret_cast<void*>(cu.getForce().getDevicePointer());
    args.atomIndex = reinterpret_cast<void*>(cu.getAtomIndexArray().getDevicePointer());
    args.positions = reinterpret_cast<void*>(packedPositions.getDevicePointer());
    args.boxVectors = usesBoxVectors ? reinterpret_cast<void*>(boxVectors.getDevicePointer()) : nullptr;
    args.forces = reinterpret_cast<void*>(forceScratch.getDevicePointer());
    args.energy = reinterpret_cast<void*>(energyScratch.getDevicePointer());
    args.stream = reinterpret_cast<void*>(openmmStream);
    args.numParticles = numParticles;
    args.paddedNumAtoms = cu.getPaddedNumAtoms();
    args.includeForces = includeForces ? 1 : 0;
    args.includeEnergy = includeEnergy ? 1 : 0;
    args.usesBoxVectors = usesBoxVectors ? 1 : 0;
    args.abiVersion = CUDAKernelAbiVersion;
    args.structSize = static_cast<int32_t>(sizeof(CUDAKernelArgs));
    args.realSize = static_cast<int32_t>(cu.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    args.reserved = 0;

    if (useCudaGraphs && includeForces && !includeEnergy) {
        startTiming(openmmStream);
        executeForceOnlyCudaGraph(openmmStream, args);
        stopTiming(openmmStream, timingCudaGraphMs, "cuda_graph");
        return 0.0;
    }

    startTiming(openmmStream);
    if (!useOpenMMInternalOrder) {
        packPositions(openmmStream);
        stopTiming(openmmStream, timingPackPositionsMs, "pack_positions");
    }
    if (usesBoxVectors) {
        startTiming(openmmStream);
        packBoxVectors(openmmStream);
        stopTiming(openmmStream, timingPackBoxVectorsMs, "pack_box_vectors");
    }

    if (includeForces)
        runner->prepare(args);

    startTiming(openmmStream);
    runner->execute(args);
    stopTiming(openmmStream, timingCUDAForceEntrypointMs, "cuda_force_entrypoint");

    if (includeForces && !useOpenMMInternalOrder) {
        startTiming(openmmStream);
        accumulateCUDAForces(forceScratch.getDevicePointer(), openmmStream);
        stopTiming(openmmStream, timingAccumulateForcesMs, "accumulate_forces");
    }

    double energy = 0.0;
    if (includeEnergy) {
        startTiming(openmmStream);
        energy = copyEnergyToHost(openmmStream);
        stopTiming(openmmStream, timingCopyEnergyMs, "copy_energy");
    }

    return energy;
}
