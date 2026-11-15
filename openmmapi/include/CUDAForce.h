#ifndef OPENMM_CUDAFORCE_FORCE_H_
#define OPENMM_CUDAFORCE_FORCE_H_

#include "CUDAKernelTypes.h"
#include "internal/windowsExportCUDAForce.h"
#include "openmm/Context.h"
#include "openmm/Force.h"
#include <string>
#include <vector>

namespace CUDAForcePlugin {

class CalcCUDAForceKernel;

/**
 * What a builder is told when a Context is created: the OpenMM context's
 * device and the system it must serve.
 */
struct CUDADeviceFacts {
    int deviceIndex;          // CUDA ordinal (process-visible numbering)
    int computeCapability;    // major * 10 + minor, e.g. 86
    int multiprocessors;
    std::string deviceName;
    std::string precision;    // "single" or "mixed"
    int numParticles;
    bool periodic;
};

/**
 * Builds the kernel library of a CUDAForce when a Context is created.  Return
 * the path of a compiled shared library exporting the force's entry point.
 * Python subclasses are wrapped by openmm_cuda.create_cuda_force(builder=...).
 */
class CUDAKernelBuilder {
public:
    virtual ~CUDAKernelBuilder() {}
    virtual std::string build(const CUDADeviceFacts& facts) = 0;
};

class OPENMM_EXPORT_CUDAFORCE CUDAForce : public OpenMM::Force {
public:
    /** A force running a prebuilt kernel library. */
    CUDAForce(const std::string& kernelLibraryPath, const std::string& kernelEntryPoint,
            CUDAInputLayout inputLayout, int numParticles);
    /**
     * A force whose kernel library `builder` builds at Context creation.  The
     * builder is not owned and must outlive every Context of the force.
     */
    CUDAForce(CUDAKernelBuilder* builder, const std::string& kernelEntryPoint,
            CUDAInputLayout inputLayout, int numParticles);

    const std::string& getKernelLibraryPath() const;
    const std::string& getKernelEntryPoint() const;
    CUDAKernelBuilder* getKernelBuilder() const;
    CUDAInputLayout getInputLayout() const;
    int getNumParticles() const;

    /** A safetensors file loaded to the device and passed to the library as args->parameters. */
    void setParametersFile(const std::string& path);
    const std::string& getParametersFile() const;

    void setUsesPeriodicBoundaryConditions(bool periodic);
    bool usesPeriodicBoundaryConditions() const;

    void setOutputsForces(bool outputsForces);
    bool getOutputsForces() const;

    void setUseCudaGraphs(bool useCudaGraphs);
    bool getUseCudaGraphs() const;

    /**
     * Select OpenMM's current internal particle order for both inputs and
     * force accumulation.  This bypasses the compatibility position/force
     * permutations; the external kernel must consume openmmPosq/atomIndex and
     * accumulate into openmmForceBuffer directly.
     */
    void setUseOpenMMInternalOrder(bool useInternalOrder);
    bool getUseOpenMMInternalOrder() const;

    // Context-side API (the library of `context`).

    /** The library the Context runs (the builder's result for a builder force). */
    std::string getKernelLibraryPathInContext(OpenMM::Context& context) const;
    /** The names of the library's outputs table. */
    std::vector<std::string> getOutputNames(OpenMM::Context& context) const;
    std::string getOutputUnits(OpenMM::Context& context, const std::string& name) const;
    int getOutputKind(OpenMM::Context& context, const std::string& name) const;
    /** Output `name` of the last evaluation (System order for per-atom outputs). */
    std::vector<double> getOutput(OpenMM::Context& context, const std::string& name) const;
    /**
     * From the next force evaluation on, append output `name` of every
     * evaluation that computes forces to a device ring of `capacity` rows.
     * Restarting resets the ring; drain at least every `capacity` steps.
     */
    void startCapture(OpenMM::Context& context, const std::string& name, int capacity) const;
    void stopCapture(OpenMM::Context& context, const std::string& name) const;
    /**
     * The rows captured since the last drain, flattened, and empties the ring.
     * Throws (after emptying) when rows were dropped because it was full.
     */
    std::vector<double> drainCapture(OpenMM::Context& context, const std::string& name) const;
    /** Synchronize and throw when the library reports a latched failure. */
    void drainLatches(OpenMM::Context& context) const;
    /** Current scratch buffer sizes in bytes. */
    std::vector<long long> getScratchBytes(OpenMM::Context& context) const;
    /** Current edge capacity of each edge list. */
    std::vector<long long> getNeighborCapacities(OpenMM::Context& context) const;

protected:
    OpenMM::ForceImpl* createImpl() const override;

private:
    CalcCUDAForceKernel& kernelIn(OpenMM::Context& context) const;
    std::string kernelLibraryPath;
    std::string kernelEntryPoint;
    CUDAKernelBuilder* builder;
    std::string parametersFile;
    CUDAInputLayout inputLayout;
    int numParticles;
    bool usePeriodic;
    bool outputsForces;
    bool useCudaGraphs;
    bool useOpenMMInternalOrder;
};

} // namespace CUDAForcePlugin

#endif
