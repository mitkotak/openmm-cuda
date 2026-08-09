#include "CUDAForceProxy.h"
#include "CUDAForce.h"
#include "openmm/serialization/SerializationNode.h"
#include <vector>

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

CUDAForceProxy::CUDAForceProxy() : SerializationProxy("CUDAForce") {
}

void CUDAForceProxy::serialize(const void* object, SerializationNode& node) const {
    const CUDAForce& force = *reinterpret_cast<const CUDAForce*>(object);
    node.setStringProperty("moduleSource", force.getModuleSource());
    node.setIntProperty("numParticles", force.getNumParticles());
    node.setIntProperty("forceGroup", force.getForceGroup());
    node.setBoolProperty("usesPeriodic", force.usesPeriodicBoundaryConditions());
    SerializationNode& kernelsNode = node.createChildNode("Kernels");
    for (const CUDAForceKernel& kernel : force.getKernels()) {
        SerializationNode& kernelNode = kernelsNode.createChildNode("Kernel");
        kernelNode.setStringProperty("name", kernel.getName());
        kernelNode.setIntProperty("gridDimX", kernel.getGridDimX());
        kernelNode.setIntProperty("gridDimY", kernel.getGridDimY());
        kernelNode.setIntProperty("gridDimZ", kernel.getGridDimZ());
        kernelNode.setIntProperty("blockDimX", kernel.getBlockDimX());
        kernelNode.setIntProperty("blockDimY", kernel.getBlockDimY());
        kernelNode.setIntProperty("blockDimZ", kernel.getBlockDimZ());
        kernelNode.setIntProperty("sharedMemBytes", kernel.getSharedMemBytes());
    }
}

void* CUDAForceProxy::deserialize(const SerializationNode& node) const {
    vector<CUDAForceKernel> kernels;
    for (const SerializationNode& kernelNode : node.getChildNode("Kernels").getChildren()) {
        kernels.push_back(CUDAForceKernel(
                kernelNode.getStringProperty("name"),
                kernelNode.getIntProperty("gridDimX"),
                kernelNode.getIntProperty("gridDimY"),
                kernelNode.getIntProperty("gridDimZ"),
                kernelNode.getIntProperty("blockDimX"),
                kernelNode.getIntProperty("blockDimY"),
                kernelNode.getIntProperty("blockDimZ"),
                kernelNode.getIntProperty("sharedMemBytes")));
    }
    CUDAForce* force = new CUDAForce(
            node.getStringProperty("moduleSource"),
            kernels,
            node.getIntProperty("numParticles"));
    force->setForceGroup(node.getIntProperty("forceGroup"));
    force->setUsesPeriodicBoundaryConditions(node.getBoolProperty("usesPeriodic"));
    return force;
}
