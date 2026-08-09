#include "internal/CUDAForceImpl.h"
#include "CUDAKernels.h"
#include "openmm/internal/ContextImpl.h"

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

CUDAForceImpl::CUDAForceImpl(const CUDAForce& owner) : owner(owner) {
}

void CUDAForceImpl::initialize(ContextImpl& context) {
    kernel = context.getPlatform().createKernel(CalcCUDAForceKernel::Name(), context);
    kernel.getAs<CalcCUDAForceKernel>().initialize(context.getSystem(), owner);
}

double CUDAForceImpl::calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool /*includeEnergy*/, int groups) {
    if ((groups&(1<<owner.getForceGroup())) != 0)
        return kernel.getAs<CalcCUDAForceKernel>().execute(context, includeForces);
    return 0.0;
}

vector<string> CUDAForceImpl::getKernelNames() {
    vector<string> names;
    names.push_back(CalcCUDAForceKernel::Name());
    return names;
}

map<string, double> CUDAForceImpl::getDefaultParameters() {
    return {};
}
