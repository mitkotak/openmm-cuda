#include "CudaForceKernelRunner.h"
#include "openmm/OpenMMException.h"
#include <dlfcn.h>
#include <sstream>

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

CudaForceKernelRunner::CudaForceKernelRunner(const string& libraryPath, const string& entryPoint) :
        libraryHandle(nullptr), kernel(nullptr), preloadKernel(nullptr),
        prepareKernel(nullptr), entryPoint(entryPoint) {
    libraryHandle = libraryPath.empty() ? dlopen(nullptr, RTLD_NOW) : dlopen(libraryPath.c_str(), RTLD_NOW);
    if (libraryHandle == nullptr) {
        stringstream message;
        message << "CUDAForce: failed to load kernel library";
        if (!libraryPath.empty())
            message << " '" << libraryPath << "'";
        message << ": " << dlerror();
        throw OpenMMException(message.str());
    }

    dlerror();
    kernel = reinterpret_cast<CUDAKernelEntryPoint>(dlsym(libraryHandle, entryPoint.c_str()));
    const char* error = dlerror();
    if (error != nullptr || kernel == nullptr) {
        stringstream message;
        message << "CUDAForce: failed to resolve kernel entry point '" << entryPoint << "'";
        if (error != nullptr)
            message << ": " << error;
        throw OpenMMException(message.str());
    }

    string preloadEntryPoint = entryPoint + "_preload";
    dlerror();
    preloadKernel = reinterpret_cast<PreloadEntryPoint>(dlsym(libraryHandle, preloadEntryPoint.c_str()));
    dlerror();

    string prepareEntryPoint = entryPoint + "_prepare";
    prepareKernel = reinterpret_cast<PrepareEntryPoint>(
            dlsym(libraryHandle, prepareEntryPoint.c_str()));
    dlerror();
}

CudaForceKernelRunner::~CudaForceKernelRunner() {
    // CUDA modules may still have runtime-owned process teardown state. Keep
    // external kernel libraries loaded until process exit.
}

void CudaForceKernelRunner::preload() const {
    if (preloadKernel == nullptr)
        return;
    int result = preloadKernel();
    if (result != 0) {
        stringstream message;
        message << "CUDAForce: preload entry point for '" << entryPoint
                << "' failed with status " << result;
        throw OpenMMException(message.str());
    }
}

bool CudaForceKernelRunner::prepare(const CUDAKernelArgs& args) const {
    if (prepareKernel == nullptr)
        return false;
    int result = prepareKernel(&args);
    if (result == 0 || result == 1)
        return result == 1;
    stringstream message;
    message << "CUDAForce: prepare entry point for '" << entryPoint
            << "' failed with status " << result;
    throw OpenMMException(message.str());
}

void CudaForceKernelRunner::execute(const CUDAKernelArgs& args) const {
    int result = kernel(&args);
    if (result != 0) {
        stringstream message;
        message << "CUDAForce: kernel entry point '" << entryPoint
                << "' failed with status " << result;
        throw OpenMMException(message.str());
    }
}
