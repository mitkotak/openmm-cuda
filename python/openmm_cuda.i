%module openmm_cuda

%pythonbegin %{
# Load OpenMM first so its package-specific library paths are available before
# the OpenMM-CUDA extension resolves libOpenMM.so.
import openmm as _openmm
%}

%include "factory.i"
%import(module="openmm") "swig/OpenMMSwigHeaders.i"
%include "swig/typemaps.i"
%include <std_string.i>
%include <std_vector.i>

%{
#include "CUDAForce.h"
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

namespace CUDAForcePlugin {

class CUDAForceKernel {
public:
    CUDAForceKernel();
    CUDAForceKernel(const std::string& name,
                    int gridDimX, int gridDimY, int gridDimZ,
                    int blockDimX, int blockDimY, int blockDimZ,
                    int sharedMemBytes);

    const std::string& getName() const;
    int getGridDimX() const;
    int getGridDimY() const;
    int getGridDimZ() const;
    int getBlockDimX() const;
    int getBlockDimY() const;
    int getBlockDimZ() const;
    int getSharedMemBytes() const;
};

}

%template(CUDAForceKernelVector) std::vector<CUDAForcePlugin::CUDAForceKernel>;

namespace CUDAForcePlugin {

class CUDAForce : public OpenMM::Force {
public:
    CUDAForce(const std::string& moduleSource,
              const std::vector<CUDAForcePlugin::CUDAForceKernel>& kernels, int numParticles);

    const std::string& getModuleSource() const;
    const std::vector<CUDAForcePlugin::CUDAForceKernel>& getKernels() const;
    int getNumParticles() const;

    void setUsesPeriodicBoundaryConditions(bool periodic);
    bool usesPeriodicBoundaryConditions() const;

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
def _load_bundled_platform_plugins():
    import ctypes as _ctypes
    import platform as _platform
    from pathlib import Path as _Path

    import openmm as _openmm

    def _has_cuda_driver():
        system = _platform.system()
        if system == "Windows":
            driver_names = ("nvcuda.dll",)
        elif system == "Darwin":
            driver_names = ()
        else:
            driver_names = ("libcuda.so.1", "libcuda.so")
        for name in driver_names:
            try:
                _ctypes.CDLL(name)
                return True
            except OSError:
                pass
        return False

    if not _has_cuda_driver():
        return

    module_dir = _Path(__file__).resolve().parent
    search_dirs = (module_dir, module_dir.parent)
    system = _platform.system()
    if system == "Windows":
        names = ("OpenMMCUDAForceCUDA.dll",)
    elif system == "Darwin":
        names = ("libOpenMMCUDAForceCUDA.dylib",)
    else:
        names = ("libOpenMMCUDAForceCUDA.so",)
    for directory in search_dirs:
        for name in names:
            path = directory / name
            if path.is_file():
                _openmm.Platform.loadPluginLibrary(str(path))
                return


_load_bundled_platform_plugins()
%}
