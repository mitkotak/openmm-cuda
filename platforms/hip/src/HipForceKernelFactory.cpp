#include "HipForceKernelFactory.h"
#include "HipForceKernels.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

extern "C" void registerPlatforms() {
}

extern "C" void registerKernelFactories() {
    try {
        Platform& platform = Platform::getPlatformByName("HIP");
        platform.registerKernelFactory(CalcCUDAForceKernel::Name(), new HipForceKernelFactory());
    }
    catch (...) {
        // The HIP platform is not available.
    }
}

KernelImpl* HipForceKernelFactory::createKernelImpl(string name, const Platform& platform, ContextImpl& context) const {
    HipContext& cu = *static_cast<HipPlatform::PlatformData*>(context.getPlatformData())->contexts[0];
    if (name == CalcCUDAForceKernel::Name())
        return new HipCalcCUDAForceKernel(name, platform, cu);
    throw OpenMMException("Tried to create kernel with illegal kernel name '"+name+"'");
}
