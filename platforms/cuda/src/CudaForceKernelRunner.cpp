#include "CudaForceKernelRunner.h"
#include "openmm/OpenMMException.h"
#include <dlfcn.h>
#include <cstdio>
#include <set>
#include <sstream>

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

template <typename Function>
static Function optionalSymbol(void* library, const string& name) {
    dlerror();
    Function function = reinterpret_cast<Function>(dlsym(library, name.c_str()));
    dlerror();
    return function;
}

static void check(int status, const string& entryPoint, const char* hook) {
    if (status == 0)
        return;
    stringstream message;
    message << "CUDAForce: " << hook << " of '" << entryPoint << "' failed with status " << status;
    throw OpenMMException(message.str());
}

CudaForceKernelRunner::CudaForceKernelRunner(const string& libraryPath, const string& entryPoint) :
        libraryHandle(nullptr), kernel(nullptr), entryPoint(entryPoint) {
    libraryHandle = libraryPath.empty() ? dlopen(nullptr, RTLD_NOW) : dlopen(libraryPath.c_str(), RTLD_NOW);
    if (libraryHandle == nullptr) {
        stringstream message;
        message << "CUDAForce: failed to load kernel library";
        if (!libraryPath.empty())
            message << " '" << libraryPath << "'";
        message << ": " << dlerror();
        throw OpenMMException(message.str());
    }
    kernel = optionalSymbol<CUDAKernelEntryPoint>(libraryHandle, entryPoint);
    if (kernel == nullptr)
        throw OpenMMException("CUDAForce: failed to resolve kernel entry point '" + entryPoint + "'");
    preloadKernel = optionalSymbol<CUDAKernelPreload>(libraryHandle, entryPoint + "_preload");
    neighborsKernel = optionalSymbol<CUDAKernelNeighbors>(libraryHandle, entryPoint + "_neighbors");
    prepareKernel = optionalSymbol<CUDAKernelPrepare>(libraryHandle, entryPoint + "_prepare");
    scratchKernel = optionalSymbol<CUDAKernelScratch>(libraryHandle, entryPoint + "_scratch");
    outputKernel = optionalSymbol<CUDAKernelOutputWriter>(libraryHandle, entryPoint + "_output");
    latchesKernel = optionalSymbol<CUDAKernelLatches>(libraryHandle, entryPoint + "_latches");
    auto table = optionalSymbol<CUDAKernelOutputs>(libraryHandle, entryPoint + "_outputs");
    if (table == nullptr)
        return;
    if (outputKernel == nullptr)
        throw OpenMMException("CUDAForce: '" + entryPoint + "' exports _outputs but no _output");
    int32_t count = 0;
    const CUDAKernelOutput* rows = table(&count);
    set<string> names;
    for (int32_t i = 0; i < count; ++i) {
        const CUDAKernelOutput& row = rows[i];
        if (row.name == nullptr || row.units == nullptr || !names.insert(row.name).second ||
                (row.dtype != CUDAKernelFloat32 && row.dtype != CUDAKernelFloat64 && row.dtype != CUDAKernelInt32) ||
                row.kind < CUDAKernelOutputScalar || row.kind > CUDAKernelOutputMatrix3x3)
            throw OpenMMException("CUDAForce: invalid row " + to_string(i) + " in the outputs table of '" + entryPoint + "'");
        outputTable.push_back(row);
    }
}

CudaForceKernelRunner::~CudaForceKernelRunner() {
    // CUDA modules may still have runtime-owned process teardown state. Keep
    // external kernel libraries loaded until process exit.
}

void CudaForceKernelRunner::preload() const {
    if (preloadKernel != nullptr)
        check(preloadKernel(), entryPoint, "preload");
}

vector<double> CudaForceKernelRunner::neighborRadii() const {
    if (neighborsKernel == nullptr)
        return {};
    double radii[CUDAKernelMaxNeighborLists] = {};
    int count = neighborsKernel(radii, CUDAKernelMaxNeighborLists);
    if (count < 0 || count > CUDAKernelMaxNeighborLists)
        throw OpenMMException("CUDAForce: neighbour query of '" + entryPoint + "' failed with status " + to_string(count));
    for (int i = 0; i < count; ++i)
        if (!(radii[i] >= 0.0) || radii[i] > 1e6)
            throw OpenMMException("CUDAForce: '" + entryPoint + "' asked for an invalid neighbour radius");
    return vector<double>(radii, radii + count);
}

bool CudaForceKernelRunner::prepare(const CUDAKernelArgs& args) const {
    if (prepareKernel == nullptr)
        return false;
    int result = prepareKernel(&args);
    if (result == 1)
        return true;
    check(result, entryPoint, "prepare");
    return false;
}

void CudaForceKernelRunner::execute(const CUDAKernelArgs& args) const {
    check(kernel(&args), entryPoint, "evaluation");
}

vector<long long> CudaForceKernelRunner::scratch(const CUDAKernelArgs& args) const {
    if (scratchKernel == nullptr)
        return {};
    int64_t bytes[CUDAKernelMaxScratch] = {};
    int count = scratchKernel(&args, bytes, CUDAKernelMaxScratch);
    if (count < 0 || count > CUDAKernelMaxScratch)
        throw OpenMMException("CUDAForce: scratch query of '" + entryPoint + "' failed with status " + to_string(count));
    for (int i = 0; i < count; ++i)
        if (bytes[i] < 0)
            throw OpenMMException("CUDAForce: scratch query of '" + entryPoint + "' asked for negative bytes");
    return vector<long long>(bytes, bytes + count);
}

void CudaForceKernelRunner::output(int index, void* destination, const CUDAKernelArgs& args) const {
    check(outputKernel(index, destination, &args), entryPoint, "output");
}

string CudaForceKernelRunner::latches(uint32_t bits) const {
    char message[1024] = {};
    if (latchesKernel != nullptr)
        latchesKernel(bits, message, sizeof(message));
    message[sizeof(message) - 1] = '\0';
    return string(message[0] ? message : "a failure latch is set") + " (bits 0x" + [bits] {
        char hex[9];
        snprintf(hex, sizeof(hex), "%x", bits);
        return string(hex);
    }() + ")";
}
