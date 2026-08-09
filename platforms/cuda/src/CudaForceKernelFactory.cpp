#include "CudaForceKernelFactory.h"
#include "CudaForceKernels.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include <exception>
#include <string>

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

extern "C" void registerPlatforms() {
}

extern "C" void registerKernelFactories() {
    try {
        Platform& platform = Platform::getPlatformByName("CUDA");
        platform.registerKernelFactory(CalcCUDAForceKernel::Name(), new CudaForceKernelFactory());
    }
    catch (std::exception& ex) {
        // The CUDA platform is not available.
    }
}

extern "C" void registerCUDAForceCudaKernelFactories() {
    try {
        Platform::getPlatformByName("CUDA");
    }
    catch (...) {
        Platform::registerPlatform(new CudaPlatform());
    }
    registerKernelFactories();
}

KernelImpl* CudaForceKernelFactory::createKernelImpl(string name, const Platform& platform, ContextImpl& context) const {
    CudaContext& cu = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData())->contexts[0];
    if (name == CalcCUDAForceKernel::Name())
        return new CudaCalcCUDAForceKernel(name, platform, cu);
    throw OpenMMException("Tried to create kernel with illegal kernel name '"+name+"'");
}
