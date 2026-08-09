#ifdef WIN32
#include <windows.h>
#endif

#include "CUDAForce.h"
#include "CUDAForceProxy.h"
#include "openmm/serialization/SerializationProxy.h"

#if defined(WIN32)
extern "C" OPENMM_EXPORT_CUDAFORCE void registerCUDAForceSerializationProxies();
BOOL WINAPI DllMain(HANDLE hModule, DWORD ul_reason_for_call, LPVOID lpReserved) {
    if (ul_reason_for_call == DLL_PROCESS_ATTACH)
        registerCUDAForceSerializationProxies();
    return TRUE;
}
#else
extern "C" void __attribute__((constructor)) registerCUDAForceSerializationProxies();
#endif

using namespace CUDAForcePlugin;
using namespace OpenMM;

extern "C" OPENMM_EXPORT_CUDAFORCE void registerCUDAForceSerializationProxies() {
    SerializationProxy::registerProxy(typeid(CUDAForce), new CUDAForceProxy());
}
