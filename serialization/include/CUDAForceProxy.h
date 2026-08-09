#ifndef OPENMM_CUDAFORCE_FORCE_PROXY_H_
#define OPENMM_CUDAFORCE_FORCE_PROXY_H_

#include "internal/windowsExportCUDAForce.h"
#include "openmm/serialization/SerializationProxy.h"

namespace OpenMM {

class OPENMM_EXPORT_CUDAFORCE CUDAForceProxy : public SerializationProxy {
public:
    CUDAForceProxy();
    void serialize(const void* object, SerializationNode& node) const override;
    void* deserialize(const SerializationNode& node) const override;
};

} // namespace OpenMM

#endif
