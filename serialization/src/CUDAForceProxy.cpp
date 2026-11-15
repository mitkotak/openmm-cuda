#include "CUDAForceProxy.h"
#include "CUDAForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/serialization/SerializationNode.h"

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

CUDAForceProxy::CUDAForceProxy() : SerializationProxy("CUDAForce") {
}

void CUDAForceProxy::serialize(const void* object, SerializationNode& node) const {
    node.setIntProperty("version", 3);
    const CUDAForce& force = *reinterpret_cast<const CUDAForce*>(object);
    if (force.getKernelBuilder() != nullptr)
        throw OpenMMException("CUDAForce: a force with a kernel builder cannot be serialized; serialize a "
                              "CUDAForce made from getKernelLibraryPathInContext(context) instead");
    node.setStringProperty("kernelLibraryPath", force.getKernelLibraryPath());
    node.setStringProperty("kernelEntryPoint", force.getKernelEntryPoint());
    node.setIntProperty("inputLayout", force.getInputLayout());
    node.setIntProperty("numParticles", force.getNumParticles());
    node.setIntProperty("forceGroup", force.getForceGroup());
    node.setBoolProperty("usesPeriodic", force.usesPeriodicBoundaryConditions());
    node.setBoolProperty("outputsForces", force.getOutputsForces());
    node.setBoolProperty("useCudaGraphs", force.getUseCudaGraphs());
    node.setBoolProperty("useOpenMMInternalOrder", force.getUseOpenMMInternalOrder());
    node.setStringProperty("parametersFile", force.getParametersFile());
}

void* CUDAForceProxy::deserialize(const SerializationNode& node) const {
    int version = node.getIntProperty("version");
    if (version < 1 || version > 3)
        throw OpenMMException("CUDAForceProxy: Unsupported version number");
    string kernelLibraryPath = node.getStringProperty("kernelLibraryPath");
    string kernelEntryPoint = node.getStringProperty("kernelEntryPoint");
    CUDAInputLayout inputLayout = static_cast<CUDAInputLayout>(node.getIntProperty("inputLayout"));
    int numParticles = node.getIntProperty("numParticles");
    CUDAForce* force = new CUDAForce(kernelLibraryPath, kernelEntryPoint, inputLayout, numParticles);
    force->setForceGroup(node.getIntProperty("forceGroup"));
    force->setUsesPeriodicBoundaryConditions(node.getBoolProperty("usesPeriodic"));
    force->setOutputsForces(node.getBoolProperty("outputsForces"));
    force->setUseCudaGraphs(node.getBoolProperty("useCudaGraphs", false));
    force->setUseOpenMMInternalOrder(
            node.getBoolProperty("useOpenMMInternalOrder", false));
    force->setParametersFile(node.getStringProperty("parametersFile", ""));
    return force;
}
