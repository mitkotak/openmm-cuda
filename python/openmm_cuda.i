%module openmm_cuda

%include "factory.i"
%import(module="openmm") "swig/OpenMMSwigHeaders.i"
%include "swig/typemaps.i"
%include <std_string.i>

%{
#include "CUDAForce.h"
#include "CUDAKernelTypes.h"
#include "OpenMM.h"
#include "OpenMMAmoeba.h"
#include "OpenMMDrude.h"
#include "openmm/RPMDIntegrator.h"
#include "openmm/RPMDMonteCarloBarostat.h"
%}

%exception {
    try {
        $action
    } catch (std::exception &e) {
        PyErr_SetString(PyExc_Exception, const_cast<char*>(e.what()));
        return NULL;
    }
}

#define OPENMM_EXPORT_CUDAFORCE
%include "CUDAKernelTypes.h"

namespace CUDAForcePlugin {

class CUDAForce : public OpenMM::Force {
public:
    CUDAForce(const std::string& kernelLibraryPath, const std::string& kernelEntryPoint,
              CUDAForcePlugin::CUDAInputLayout inputLayout, int numParticles);

    const std::string& getKernelLibraryPath() const;
    const std::string& getKernelEntryPoint() const;
    CUDAForcePlugin::CUDAInputLayout getInputLayout() const;
    int getNumParticles() const;

    void setUsesPeriodicBoundaryConditions(bool periodic);
    bool usesPeriodicBoundaryConditions() const;

    void setOutputsForces(bool outputsForces);
    bool getOutputsForces() const;

    void setUseCudaGraphs(bool useCudaGraphs);
    bool getUseCudaGraphs() const;

    void setUseOpenMMInternalOrder(bool useInternalOrder);
    bool getUseOpenMMInternalOrder() const;

    %extend {
        static CUDAForcePlugin::CUDAForce& cast(OpenMM::Force& force) {
            return dynamic_cast<CUDAForcePlugin::CUDAForce&>(force);
        }

        static bool isinstance(OpenMM::Force& force) {
            return (dynamic_cast<CUDAForcePlugin::CUDAForce*>(&force) != NULL);
        }
    }
};

}

%pythoncode %{
from pathlib import Path as _Path
from openmm import Platform as _Platform

def load_cuda_plugin(plugin_dir: str | None = None) -> list[str]:
    """Load OpenMM-CUDA CUDA kernel factories from an OpenMM plugin directory."""
    if plugin_dir is None:
        plugin_dir = _Platform.getDefaultPluginsDirectory()
    return _Platform.loadPluginsFromDirectory(str(_Path(plugin_dir)))

%}
