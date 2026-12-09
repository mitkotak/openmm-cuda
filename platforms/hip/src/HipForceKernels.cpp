#include "HipForceKernels.h"
#include "CudaForceKernelRunner.h"
#include "CUDAForceKernelSources.h"
#include "SafetensorsReader.h"
#include "openmm/OpenMMException.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/hip/HipNonbondedUtilities.h"
#include "openmm/internal/ContextImpl.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>
#include <string>

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

#define CHECK_RESULT(result, prefix)                                             \
    if (result != hipSuccess) {                                                \
        stringstream m;                                                          \
        m << prefix << ": " << cu.getErrorString(result) << " (" << result << ")"\
          << " at " << __FILE__ << ":" << __LINE__;                             \
        throw OpenMMException(m.str());                                          \
    }

static const int kElements[] = {1, -1, 3, 9};   // per CUDAKernelOutputKind; -1 = numParticles

// hipDeviceptr_t is void* on AMD, so offsets go through char*.
static hipDeviceptr_t at(hipDeviceptr_t base, size_t offset) {
    return static_cast<char*>(base)+offset;
}

// HipContext is read through ComputeContext's virtual calls only.  The openmm-hip wheel's libOpenMMHIP lays it out
// differently from the openmm wheel's HipContext.h (16 bytes shorter from the box members on, OpenMM 8.6.1), so the
// header's inline accessors past them (getForce, getDevice, getPeriodicBox*Pointer) read the wrong members.
struct HipBox {
    float4 size, invSize, x, y, z;   // the kernels' real4 box arguments (single and mixed precision: real is float)
};

static HipBox hipBox(const ComputeContext& cc) {
    Vec3 a, b, c;
    cc.getPeriodicBoxVectors(a, b, c);
    HipBox box;
    box.size = make_float4(a[0], b[1], c[2], 0.0f);
    box.invSize = make_float4(1.0/a[0], 1.0/b[1], 1.0/c[2], 0.0f);
    box.x = make_float4(a[0], a[1], a[2], 0.0f);
    box.y = make_float4(b[0], b[1], b[2], 0.0f);
    box.z = make_float4(c[0], c[1], c[2], 0.0f);
    return box;
}

HipCalcCUDAForceKernel::HipCalcCUDAForceKernel(string name, const Platform& platform, HipContext& cu) :
        CalcCUDAForceKernel(name, platform), cu(cu),
        cudaGraph(nullptr), cudaGraphExec(nullptr), cudaGraphCaptureStream(nullptr), boxUploaded(false),
        parameterData(0), usesOpenMMNeighbors(false), pinnedEdgeStatus(nullptr), edgeStatusEvent(nullptr),
        latchHost(nullptr), latchDevice(0),
        numParticles(0), usesBoxVectors(false), outputIsForce(true), useCudaGraphs(false),
        useOpenMMInternalOrder(false), useMixedPrecision(false), cudaGraphCaptured(false), graphInvalid(false),
        initialized(false) {
}

HipCalcCUDAForceKernel::~HipCalcCUDAForceKernel() {
    if (!initialized)
        return;
    ContextSelector selector(cu);
    hipStreamSynchronize(cu.getCurrentStream());
    if (cudaGraphExec != nullptr)
        hipGraphExecDestroy(cudaGraphExec);
    if (cudaGraph != nullptr)
        hipGraphDestroy(cudaGraph);
    if (cudaGraphCaptureStream != nullptr)
        hipStreamDestroy(cudaGraphCaptureStream);
    if (edgeStatusEvent != nullptr)
        hipEventDestroy(edgeStatusEvent);
    if (pinnedEdgeStatus != nullptr)
        hipHostFree(pinnedEdgeStatus);
    if (latchHost != nullptr)
        hipHostFree(latchHost);
    if (parameterData != 0)
        hipFree(parameterData);
    for (hipDeviceptr_t buffer : scratchBuffers)
        hipFree(buffer);
    for (const Capture& capture : captures) {
        hipFree(capture.ring);
        hipFree(capture.control);
    }
    for (auto& stage : outputStages)
        hipFree(stage.second);
}

void HipCalcCUDAForceKernel::initialize(const System& system, const CUDAForce& force) {
    if (cu.getNumContexts() != 1)
        throw OpenMMException("CUDAForce HIP backend currently supports only a single HIP device");
    // Precision.  double is refused (libraries are float32: args->realSize is
    // 4); mixed hands the library OpenMM's posqCorrection, the low bits of
    // every position (developer guide, "Numerical Precision"); single passes
    // NULL there.
    if (cu.getUseDoublePrecision())
        throw OpenMMException("CUDAForce HIP backend does not support double-precision OpenMM contexts; "
                              "use Precision 'single' or 'mixed'");
    useMixedPrecision = cu.getUseMixedPrecision();
    if (useMixedPrecision && !cu.getPosqCorrection().isInitialized())
        throw OpenMMException("CUDAForce HIP backend: the OpenMM context reports mixed precision but "
                              "posqCorrection is not allocated");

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
    libraryPath = force.getKernelLibraryPath();
    if (force.getKernelBuilder() != nullptr) {
        CUDADeviceFacts facts;
        int major = 0, minor = 0, multiprocessors = 0;
        char name[256] = {};
        hipDevice_t device;
        CHECK_RESULT(hipDeviceGet(&device, cu.getDeviceIndex()), "Failed to get the CUDAForce HIP device");
        hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, device);
        hipDeviceGetAttribute(&minor, hipDeviceAttributeComputeCapabilityMinor, device);
        hipDeviceGetAttribute(&multiprocessors, hipDeviceAttributeMultiprocessorCount, device);
        hipDeviceGetName(name, sizeof(name)-1, device);
        facts.deviceIndex = cu.getDeviceIndex();
        facts.computeCapability = 10*major+minor;
        facts.multiprocessors = multiprocessors;
        facts.deviceName = name;
        facts.precision = useMixedPrecision ? "mixed" : "single";
        facts.numParticles = numParticles;
        facts.periodic = force.usesPeriodicBoundaryConditions();
        libraryPath = force.getKernelBuilder()->build(facts);
        if (libraryPath.empty())
            throw OpenMMException("CUDAForce: the kernel builder returned no library path");
    }
    runner = std::make_unique<CudaForceKernelRunner>(libraryPath, force.getKernelEntryPoint());
    captures.resize(runner->outputs().size());
    if (useCudaGraphs)
        CHECK_RESULT(hipStreamCreateWithFlags(&cudaGraphCaptureStream, hipStreamNonBlocking),
                "Failed to create CUDAForce HIP graph capture stream");

    initializeNeighbors(force);
    map<string, string> defines;
    defines["NUM_ATOMS"] = cu.intToString(cu.getNumAtoms());
    defines["PADDED_NUM_ATOMS"] = cu.intToString(cu.getPaddedNumAtoms());
    defines["NUM_BLOCKS"] = cu.intToString(cu.getNumAtomBlocks());
    defines["TILE_SIZE"] = cu.intToString(HipContext::TileSize);
    if (force.usesPeriodicBoundaryConditions())
        defines["USE_PERIODIC"] = "1";
    hipModule_t program = cu.createModule(CUDAForceKernelSources::cudaForce+CUDAForceKernelSources::neighbors, defines);
    packPositionsKernel = cu.getKernel(program, "packPositions");
    addForcesKernel = cu.getKernel(program, "addForces");
    updateBoxVectorsKernel = cu.getKernel(program, "updateBoxVectors");
    appendCaptureRowKernel = cu.getKernel(program, "appendCaptureRow");
    visitPairsKernel = cu.getKernel(program, "visitPairs");
    scanRowsKernel = cu.getKernel(program, "scanRows");
    sortRowsKernel = cu.getKernel(program, "sortRows");

    packedPositions.initialize(cu, 3*max(numParticles, 1), sizeof(float), "cudaForcePackedPositions");
    boxVectors.initialize(cu, 9, sizeof(float), "cudaForceBoxVectors");
    forceScratch.initialize(cu, 3*max(numParticles, 1), sizeof(float), "cudaForceScratch");
    energyScratch.initialize(cu, 1, sizeof(float), "cudaForceEnergyScratch");
    CHECK_RESULT(hipHostMalloc(reinterpret_cast<void**>(&latchHost), sizeof(uint32_t), hipHostMallocMapped),
            "Failed to allocate the CUDAForce latch");
    *latchHost = 0;
    CHECK_RESULT(hipHostGetDevicePointer(&latchDevice, latchHost, 0), "Failed to map the CUDAForce latch");
    if (!force.getParametersFile().empty())
        loadParameters(force.getParametersFile());
    runner->preload();
    initialized = true;
}

void HipCalcCUDAForceKernel::loadParameters(const string& path) {
    SafetensorsFile file = readSafetensors(path);
    vector<size_t> offsets;
    size_t total = 0;
    for (const SafetensorsTensor& tensor : file.tensors) {
        offsets.push_back(total);
        total += (tensor.nbytes+255)/256*256;
    }
    if (total > 0) {
        CHECK_RESULT(hipMalloc(&parameterData, total), "Failed to allocate CUDAForce parameters");
        for (size_t i = 0; i < file.tensors.size(); i++)
            if (file.tensors[i].nbytes > 0)
                CHECK_RESULT(hipMemcpyHtoD(at(parameterData, offsets[i]), file.data.data()+file.tensors[i].begin,
                        file.tensors[i].nbytes), "Failed to upload CUDAForce parameters");
    }
    parameterNames.reserve(file.tensors.size());
    for (size_t i = 0; i < file.tensors.size(); i++) {
        const SafetensorsTensor& tensor = file.tensors[i];
        parameterNames.push_back(tensor.name);
        CUDAKernelParameter parameter = {};
        parameter.data = at(parameterData, offsets[i]);
        parameter.dtype = tensor.dtype;
        parameter.rank = static_cast<int32_t>(tensor.shape.size());
        for (size_t d = 0; d < tensor.shape.size(); d++)
            parameter.shape[d] = tensor.shape[d];
        parameter.nbytes = tensor.nbytes;
        parameterTable.push_back(parameter);
    }
    for (size_t i = 0; i < parameterTable.size(); i++)
        parameterTable[i].name = parameterNames[i].c_str();
}

void HipCalcCUDAForceKernel::initializeNeighbors(const CUDAForce& force) {
    vector<double> radii = runner->neighborRadii();
    if (radii.empty())
        return;
    // Finite radii only: register an interaction on OpenMM's NonbondedUtilities
    // so OpenMM builds its neighbour list at the largest radius; an all-pairs
    // list (radius 0) enumerates block pairs and needs nothing from OpenMM.
    usesOpenMMNeighbors = all_of(radii.begin(), radii.end(), [](double r) { return r > 0; });
    if (usesOpenMMNeighbors)
        cu.getNonbondedUtilities().addInteraction(true, force.usesPeriodicBoundaryConditions(), false,
                *max_element(radii.begin(), radii.end()), {}, "", force.getForceGroup(), true, true);
    int padded = cu.getPaddedNumAtoms();
    for (double radius : radii) {
        auto list = std::make_unique<EdgeList>();
        list->radius = radius;
        list->rowCount.initialize<int>(cu, padded, "cudaForceRowCount");
        list->rowStart.initialize<int>(cu, padded+1, "cudaForceRowStart");
        list->rowCursor.initialize<int>(cu, padded+1, "cudaForceRowCursor");
        list->neighbors.initialize<int>(cu, 1, "cudaForceNeighbors");   // regrown by the first evaluation
        edgeLists.push_back(std::move(list));
    }
    neighborTable.resize(edgeLists.size());
    edgeStatus.initialize<int>(cu, 2*edgeLists.size(), "cudaForceEdgeStatus");
    CHECK_RESULT(hipHostMalloc(reinterpret_cast<void**>(&pinnedEdgeStatus), 2*edgeLists.size()*sizeof(int), hipHostMallocDefault),
            "Failed to allocate CUDAForce pinned edge status");
    CHECK_RESULT(hipEventCreateWithFlags(&edgeStatusEvent, hipEventDisableTiming), "Failed to create CUDAForce event");
}

// Rebuilds every edge list on `stream`.  False when this evaluation must be
// repeated: OpenMM's own arrays overflowed (OpenMM regrows them) or an edge
// list did not fit (regrown here); the caller marks the forces invalid, and
// OpenMM's ContextImpl::calcForcesAndEnergy runs the evaluation again.
bool HipCalcCUDAForceKernel::buildEdgeLists(hipStream_t stream) {
    if (edgeLists.empty())
        return true;
    HipNonbondedUtilities& nb = cu.getNonbondedUtilities();
    hipDeviceptr_t none = 0;
    hipDeviceptr_t posq = cu.getPosq().getDevicePointer();
    int allPairs = usesOpenMMNeighbors ? 0 : 1;
    int numExclusionTiles = usesOpenMMNeighbors ? (int) nb.getExclusionTiles().getSize() : 0;
    unsigned int maxTiles = usesOpenMMNeighbors ? (unsigned int) nb.getInteractingTiles().getSize() : 0;
    unsigned int maxPairs = usesOpenMMNeighbors ? (unsigned int) nb.getSinglePairs().getSize() : 0;
    hipDeviceptr_t& exclusionTiles = usesOpenMMNeighbors ? nb.getExclusionTiles().getDevicePointer() : none;
    hipDeviceptr_t& interactionCount = usesOpenMMNeighbors ? nb.getInteractionCount().getDevicePointer() : none;
    hipDeviceptr_t& interactingTiles = usesOpenMMNeighbors ? nb.getInteractingTiles().getDevicePointer() : none;
    hipDeviceptr_t& interactingAtoms = usesOpenMMNeighbors ? nb.getInteractingAtoms().getDevicePointer() : none;
    hipDeviceptr_t& singlePairs = usesOpenMMNeighbors ? nb.getSinglePairs().getDevicePointer() : none;
    CHECK_RESULT(hipMemsetD32Async(edgeStatus.getDevicePointer(), 0, edgeStatus.getSize(), stream),
            "Failed to clear CUDAForce edge status");
    int visitBlocks = 4*cu.getNumThreadBlocks();
    HipBox box = hipBox(cu);
    for (size_t i = 0; i < edgeLists.size(); i++) {
        EdgeList& list = *edgeLists[i];
        // Radius 0 = every pair.
        float radius2 = list.radius > 0 ? static_cast<float>(list.radius*list.radius) : INFINITY;
        long long capacity = list.neighbors.getSize();
        hipDeviceptr_t status = at(edgeStatus.getDevicePointer(), 2*i*sizeof(int));
        CHECK_RESULT(hipMemsetD32Async(list.rowCount.getDevicePointer(), 0, list.rowCount.getSize(), stream),
                "Failed to clear CUDAForce row counts");
        for (int mode = 0; mode < 2; mode++) {
            void* args[] = {&mode, &allPairs, &radius2, &posq, &box.size, &box.invSize, &box.x, &box.y, &box.z,
                    &exclusionTiles, &numExclusionTiles, &interactionCount,
                    &interactingTiles, &interactingAtoms, &maxTiles, &singlePairs, &maxPairs,
                    &list.rowStart.getDevicePointer(), &list.rowCount.getDevicePointer(),
                    &list.rowCursor.getDevicePointer(), &list.neighbors.getDevicePointer(), &capacity, &status};
            CHECK_RESULT(hipModuleLaunchKernel(visitPairsKernel, visitBlocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr),
                    "Failed to launch CUDAForce pair visit");
            if (mode == 0) {
                void* scanArgs[] = {&list.rowCount.getDevicePointer(), &list.rowStart.getDevicePointer(),
                        &list.rowCursor.getDevicePointer(), &status};
                CHECK_RESULT(hipModuleLaunchKernel(scanRowsKernel, 1, 1, 1, 1024, 1, 1, 0, stream, scanArgs, nullptr),
                        "Failed to launch CUDAForce row scan");
            }
        }
        void* sortArgs[] = {&list.rowStart.getDevicePointer(), &list.neighbors.getDevicePointer(), &capacity};
        CHECK_RESULT(hipModuleLaunchKernel(sortRowsKernel, (cu.getPaddedNumAtoms()+127)/128, 1, 1, 128, 1, 1, 0, stream,
                sortArgs, nullptr), "Failed to launch CUDAForce row sort");
    }
    CHECK_RESULT(hipMemcpyDtoHAsync(pinnedEdgeStatus, edgeStatus.getDevicePointer(), edgeStatus.getSize()*sizeof(int),
            stream), "Failed to download CUDAForce edge status");
    CHECK_RESULT(hipEventRecord(edgeStatusEvent, stream), "Failed to record CUDAForce edge status event");
    CHECK_RESULT(hipEventSynchronize(edgeStatusEvent), "Failed to wait for CUDAForce edge status");
    bool valid = true;
    for (size_t i = 0; i < edgeLists.size(); i++) {
        EdgeList& list = *edgeLists[i];
        if (pinnedEdgeStatus[2*i] != 0)
            valid = false;   // OpenMM's tiles or single pairs overflowed
        else if (pinnedEdgeStatus[2*i+1] > (long long) list.neighbors.getSize()) {
            if (pinnedEdgeStatus[2*i+1] == INT_MAX)
                throw OpenMMException("CUDAForce: an edge list has 2^31 edges or more");
            list.neighbors.resize(min<long long>(INT_MAX, 1.2*pinnedEdgeStatus[2*i+1]+1024));
            invalidateGraph();
            valid = false;
        }
        neighborTable[i].radius = list.radius;
        neighborTable[i].rowStart = reinterpret_cast<const int32_t*>(list.rowStart.getDevicePointer());
        neighborTable[i].neighbors = reinterpret_cast<const int32_t*>(list.neighbors.getDevicePointer());
        neighborTable[i].capacity = list.neighbors.getSize();
    }
    return valid;
}

CUDAKernelArgs HipCalcCUDAForceKernel::makeArgs(hipStream_t stream, bool includeForces, bool includeEnergy) {
    CUDAKernelArgs args = {};
    args.abiVersion = CUDAKernelAbiVersion;
    args.structSize = static_cast<int32_t>(sizeof(CUDAKernelArgs));
    args.openmmPosq = reinterpret_cast<void*>(cu.getPosq().getDevicePointer());
    // Null in single precision: posqCorrection is never allocated there.
    args.openmmPosqCorrection = useMixedPrecision
            ? reinterpret_cast<void*>(cu.getPosqCorrection().getDevicePointer()) : nullptr;
    args.openmmForceBuffer = reinterpret_cast<void*>(cu.getLongForceBuffer().getDevicePointer());
    args.atomIndex = reinterpret_cast<void*>(cu.getAtomIndexArray().getDevicePointer());
    args.positions = reinterpret_cast<void*>(packedPositions.getDevicePointer());
    args.forces = reinterpret_cast<void*>(forceScratch.getDevicePointer());
    args.boxVectors = usesBoxVectors ? reinterpret_cast<void*>(boxVectors.getDevicePointer()) : nullptr;
    args.energy = reinterpret_cast<void*>(energyScratch.getDevicePointer());
    args.stream = reinterpret_cast<void*>(stream);
    args.numParticles = numParticles;
    args.paddedNumAtoms = cu.getPaddedNumAtoms();
    args.includeForces = includeForces ? 1 : 0;
    args.includeEnergy = includeEnergy ? 1 : 0;
    args.usesBoxVectors = usesBoxVectors ? 1 : 0;
    args.realSize = static_cast<int32_t>(sizeof(float));
    args.parameters = parameterTable.data();
    args.numParameters = static_cast<int32_t>(parameterTable.size());
    args.numScratch = static_cast<int32_t>(scratchPointers.size());
    args.scratch = scratchPointers.data();
    args.scratchBytes = reinterpret_cast<const int64_t*>(scratchBytes.data());
    args.numNeighborLists = static_cast<int32_t>(neighborTable.size());
    args.neighborLists = neighborTable.data();
    args.latch = reinterpret_cast<uint32_t*>(latchDevice);
    return args;
}

// Grows the library's scratch buffers to what E_scratch asks for (never
// shrinks; a (re)allocated buffer is zero-filled).  True when a pointer moved.
bool HipCalcCUDAForceKernel::sizeScratch(const CUDAKernelArgs& args) {
    vector<long long> required = runner->scratch(args);
    bool moved = false;
    for (size_t i = 0; i < required.size(); i++) {
        if (i == scratchBuffers.size()) {
            scratchBuffers.push_back(0);
            scratchPointers.push_back(nullptr);
            scratchBytes.push_back(0);
        }
        if (required[i] <= scratchBytes[i])
            continue;
        if (!moved)
            CHECK_RESULT(hipStreamSynchronize(cu.getCurrentStream()), "Failed to synchronize before a scratch regrow");
        moved = true;
        if (scratchBuffers[i] != 0)
            hipFree(scratchBuffers[i]);
        scratchBuffers[i] = 0;
        scratchBytes[i] = 0;
        CHECK_RESULT(hipMalloc(&scratchBuffers[i], required[i]), "Failed to allocate a CUDAForce scratch buffer");
        CHECK_RESULT(hipMemsetD8(scratchBuffers[i], 0, required[i]), "Failed to clear a CUDAForce scratch buffer");
        scratchPointers[i] = reinterpret_cast<void*>(scratchBuffers[i]);
        scratchBytes[i] = required[i];
    }
    return moved;
}

void HipCalcCUDAForceKernel::packPositions(hipStream_t stream) {
    void* args[] = {&packedPositions.getDevicePointer(), &cu.getPosq().getDevicePointer(),
                    &cu.getAtomIndexArray().getDevicePointer(), &numParticles};
    CHECK_RESULT(hipModuleLaunchKernel(packPositionsKernel, (numParticles+255)/256, 1, 1, 256, 1, 1, 0, stream, args, nullptr),
            "Failed to launch CUDAForce position packing kernel");
}

void HipCalcCUDAForceKernel::packBoxVectors(hipStream_t stream) {
    // OpenMM keeps the box on the host, so it cannot live inside the captured
    // graph; the device buffer is refreshed only when the box changed.
    Vec3 box[3];
    cu.getPeriodicBoxVectors(box[0], box[1], box[2]);
    if (boxUploaded && box[0] == uploadedBox[0] && box[1] == uploadedBox[1] && box[2] == uploadedBox[2])
        return;
    for (int i = 0; i < 3; i++)
        uploadedBox[i] = box[i];
    boxUploaded = true;
    HipBox vectors = hipBox(cu);
    void* args[] = {&boxVectors.getDevicePointer(), &vectors.x, &vectors.y, &vectors.z};
    CHECK_RESULT(hipModuleLaunchKernel(updateBoxVectorsKernel, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr),
            "Failed to launch CUDAForce box vector packing kernel");
}

void HipCalcCUDAForceKernel::accumulateForces(hipStream_t stream) {
    int paddedNumAtoms = cu.getPaddedNumAtoms();
    int forceSign = (outputIsForce ? 1 : -1);
    void* args[] = {&forceScratch.getDevicePointer(), &cu.getLongForceBuffer().getDevicePointer(),
                    &cu.getAtomIndexArray().getDevicePointer(), &numParticles, &paddedNumAtoms, &forceSign};
    CHECK_RESULT(hipModuleLaunchKernel(addForcesKernel, (numParticles+255)/256, 1, 1, 256, 1, 1, 0, stream, args, nullptr),
            "Failed to launch CUDAForce force accumulation kernel");
}

// The library's evaluation, the compatibility force scatter and the capture
// appends, on `stream` (captured into the step graph on the graph path).
void HipCalcCUDAForceKernel::evaluate(const CUDAKernelArgs& args, hipStream_t stream, bool includeForces) {
    runner->execute(args);
    if (includeForces && !useOpenMMInternalOrder)
        accumulateForces(stream);
    if (!includeForces)
        return;
    for (size_t i = 0; i < captures.size(); i++) {
        Capture& capture = captures[i];
        if (!capture.active)
            continue;
        hipDeviceptr_t stage = outputStage(i);
        runner->output(i, reinterpret_cast<void*>(stage), args);
        int rowBytes = outputBytes(i);
        void* appendArgs[] = {&stage, &capture.ring, &capture.control, &rowBytes};
        CHECK_RESULT(hipModuleLaunchKernel(appendCaptureRowKernel, 1, 1, 1, 128, 1, 1, 0, stream, appendArgs, nullptr),
                "Failed to launch CUDAForce capture append");
    }
}

void HipCalcCUDAForceKernel::invalidateGraph() {
    graphInvalid = true;
}

// No synchronization: a latch set by work still in flight is reported by a
// later evaluation or by drainLatches.
void HipCalcCUDAForceKernel::checkLatches() {
    uint32_t bits = *static_cast<volatile uint32_t*>(latchHost);
    if (bits == 0)
        return;
    *static_cast<volatile uint32_t*>(latchHost) = 0;
    throw OpenMMException("CUDAForce: kernel library '" + libraryPath + "' latched a failure: " + runner->latches(bits));
}

double HipCalcCUDAForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    if (!initialized)
        throw OpenMMException("CUDAForce HIP backend has not been initialized");
    if (!includeForces && !includeEnergy)
        return 0.0;
    ContextSelector selector(cu);
    hipStream_t stream = cu.getCurrentStream();
    if (!useOpenMMInternalOrder)
        packPositions(stream);
    if (usesBoxVectors)
        packBoxVectors(stream);
    if (!buildEdgeLists(stream)) {
        cu.setForcesValid(false);
        return 0.0;
    }
    CUDAKernelArgs args = makeArgs(stream, includeForces, includeEnergy);
    if (sizeScratch(args)) {
        invalidateGraph();
        args = makeArgs(stream, includeForces, includeEnergy);
    }
    if (runner->prepare(args))
        invalidateGraph();

    if (useCudaGraphs && includeForces && !includeEnergy) {
        if (graphInvalid && cudaGraphCaptured) {
            CHECK_RESULT(hipGraphExecDestroy(cudaGraphExec), "Failed to destroy the CUDAForce HIP graph executable");
            CHECK_RESULT(hipGraphDestroy(cudaGraph), "Failed to destroy the CUDAForce HIP graph");
            cudaGraphExec = nullptr;
            cudaGraph = nullptr;
            cudaGraphCaptured = false;
        }
        graphInvalid = false;
        if (!cudaGraphCaptured) {
            CUDAKernelArgs captureArgs = args;
            captureArgs.stream = reinterpret_cast<void*>(cudaGraphCaptureStream);
            CHECK_RESULT(hipStreamBeginCapture(cudaGraphCaptureStream, hipStreamCaptureModeGlobal),
                    "Failed to begin CUDAForce HIP graph capture");
            try {
                evaluate(captureArgs, cudaGraphCaptureStream, true);
            }
            catch (...) {
                hipGraph_t discarded = nullptr;
                hipStreamEndCapture(cudaGraphCaptureStream, &discarded);
                if (discarded != nullptr)
                    hipGraphDestroy(discarded);
                throw;
            }
            CHECK_RESULT(hipStreamEndCapture(cudaGraphCaptureStream, &cudaGraph),
                    "Failed to end CUDAForce HIP graph capture");
            CHECK_RESULT(hipGraphInstantiate(&cudaGraphExec, cudaGraph, nullptr, nullptr, 0), "Failed to instantiate CUDAForce HIP graph");
            cudaGraphCaptured = true;
        }
        CHECK_RESULT(hipGraphLaunch(cudaGraphExec, stream), "Failed to launch CUDAForce HIP graph");
    }
    else
        evaluate(args, stream, includeForces);
    checkLatches();
    if (!includeEnergy)
        return 0.0;
    float energy = 0.0f;
    CHECK_RESULT(hipMemcpyDtoHAsync(&energy, energyScratch.getDevicePointer(), sizeof(float), stream),
            "Failed to copy CUDAForce energy to host");
    CHECK_RESULT(hipStreamSynchronize(stream), "Failed to synchronize CUDAForce energy copy");
    return static_cast<double>(energy);
}

string HipCalcCUDAForceKernel::getLibraryPath() const {
    return libraryPath;
}

int HipCalcCUDAForceKernel::outputIndex(const string& name) const {
    const vector<CUDAKernelOutput>& outputs = runner->outputs();
    for (size_t i = 0; i < outputs.size(); i++)
        if (name == outputs[i].name)
            return static_cast<int>(i);
    throw OpenMMException("CUDAForce: kernel library '" + libraryPath + "' has no output '" + name + "'");
}

int HipCalcCUDAForceKernel::outputBytes(int index) const {
    const CUDAKernelOutput& output = runner->outputs()[index];
    int elements = kElements[output.kind] < 0 ? numParticles : kElements[output.kind];
    return elements*dtypeSize(output.dtype);
}

hipDeviceptr_t HipCalcCUDAForceKernel::outputStage(int index) {
    hipDeviceptr_t& stage = outputStages[index];
    if (stage == 0)
        CHECK_RESULT(hipMalloc(&stage, max(outputBytes(index), 1)), "Failed to allocate a CUDAForce output stage");
    return stage;
}

vector<string> HipCalcCUDAForceKernel::getOutputNames() const {
    vector<string> names;
    for (const CUDAKernelOutput& output : runner->outputs())
        names.push_back(output.name);
    return names;
}

string HipCalcCUDAForceKernel::getOutputUnits(const string& name) const {
    return runner->outputs()[outputIndex(name)].units;
}

int HipCalcCUDAForceKernel::getOutputKind(const string& name) const {
    return runner->outputs()[outputIndex(name)].kind;
}

static vector<double> toDoubles(const vector<char>& bytes, int dtype) {
    vector<double> values;
    size_t size = dtypeSize(dtype);
    for (size_t at = 0; at+size <= bytes.size(); at += size) {
        if (dtype == CUDAKernelFloat32) {
            float value;
            memcpy(&value, &bytes[at], size);
            values.push_back(value);
        }
        else if (dtype == CUDAKernelFloat64) {
            double value;
            memcpy(&value, &bytes[at], size);
            values.push_back(value);
        }
        else {
            int32_t value;
            memcpy(&value, &bytes[at], size);
            values.push_back(value);
        }
    }
    return values;
}

vector<double> HipCalcCUDAForceKernel::getOutput(const string& name) {
    int index = outputIndex(name);
    ContextSelector selector(cu);
    hipStream_t stream = cu.getCurrentStream();
    CUDAKernelArgs args = makeArgs(stream, true, false);
    hipDeviceptr_t stage = outputStage(index);
    runner->output(index, reinterpret_cast<void*>(stage), args);
    vector<char> bytes(outputBytes(index));
    CHECK_RESULT(hipMemcpyDtoHAsync(bytes.data(), stage, bytes.size(), stream), "Failed to copy a CUDAForce output");
    CHECK_RESULT(hipStreamSynchronize(stream), "Failed to synchronize a CUDAForce output copy");
    checkLatches();
    return toDoubles(bytes, runner->outputs()[index].dtype);
}

void HipCalcCUDAForceKernel::startCapture(const string& name, int capacity) {
    if (capacity <= 0)
        throw OpenMMException("CUDAForce: capture capacity must be positive");
    Capture& capture = captures[outputIndex(name)];
    ContextSelector selector(cu);
    // An in-flight step may still append to the old ring.
    CHECK_RESULT(hipStreamSynchronize(cu.getCurrentStream()), "Failed to synchronize before a capture start");
    if (capture.capacity != capacity) {
        if (capture.ring != 0)
            hipFree(capture.ring);
        capture.ring = 0;
        capture.capacity = 0;
        CHECK_RESULT(hipMalloc(&capture.ring, (size_t) capacity*outputBytes(outputIndex(name))),
                "Failed to allocate a CUDAForce capture ring");
        capture.capacity = capacity;
    }
    if (capture.control == 0)
        CHECK_RESULT(hipMalloc(&capture.control, 3*sizeof(int)), "Failed to allocate a CUDAForce capture ring");
    outputStage(outputIndex(name));   // allocated here: never during graph capture
    int words[3] = {0, 0, capacity};
    CHECK_RESULT(hipMemcpyHtoD(capture.control, words, sizeof(words)), "Failed to reset a CUDAForce capture ring");
    capture.active = true;
    invalidateGraph();
}

void HipCalcCUDAForceKernel::stopCapture(const string& name) {
    Capture& capture = captures[outputIndex(name)];
    if (capture.active)
        invalidateGraph();
    capture.active = false;
}

vector<double> HipCalcCUDAForceKernel::drainCapture(const string& name) {
    int index = outputIndex(name);
    Capture& capture = captures[index];
    if (capture.control == 0)
        return {};
    ContextSelector selector(cu);
    CHECK_RESULT(hipStreamSynchronize(cu.getCurrentStream()), "Failed to synchronize before a capture drain");
    int words[3];
    CHECK_RESULT(hipMemcpyDtoH(words, capture.control, sizeof(words)), "Failed to read a CUDAForce capture ring");
    vector<char> bytes((size_t) words[0]*outputBytes(index));
    if (!bytes.empty())
        CHECK_RESULT(hipMemcpyDtoH(bytes.data(), capture.ring, bytes.size()), "Failed to read a CUDAForce capture ring");
    CHECK_RESULT(hipMemsetD32(capture.control, 0, 2), "Failed to reset a CUDAForce capture ring");
    if (words[1] != 0)
        throw OpenMMException("CUDAForce: " + to_string(words[1]) + " rows of output '" + name +
                "' were dropped by a full capture ring of " + to_string(words[2]) + "; drain more often");
    return toDoubles(bytes, runner->outputs()[index].dtype);
}

void HipCalcCUDAForceKernel::drainLatches() {
    ContextSelector selector(cu);
    CHECK_RESULT(hipStreamSynchronize(cu.getCurrentStream()), "Failed to synchronize before a latch drain");
    checkLatches();
}

vector<long long> HipCalcCUDAForceKernel::getScratchBytes() const {
    return scratchBytes;
}

vector<long long> HipCalcCUDAForceKernel::getNeighborCapacities() const {
    vector<long long> capacities;
    for (const auto& list : edgeLists)
        capacities.push_back(list->neighbors.getSize());
    return capacities;
}
