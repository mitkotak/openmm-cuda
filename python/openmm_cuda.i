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
#include <stdexcept>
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

%typemap(in) const std::vector<CUDAForcePlugin::CUDAForceKernel>& (
        std::vector<CUDAForcePlugin::CUDAForceKernel> temp) {
    if (!PySequence_Check($input) || PyUnicode_Check($input) || PyBytes_Check($input)) {
        PyErr_SetString(PyExc_TypeError, "Expected a sequence of CUDAForceKernel");
        SWIG_fail;
    }
    Py_ssize_t len = PySequence_Size($input);
    if (len < 0)
        SWIG_fail;
    temp.clear();
    temp.reserve(static_cast<size_t>(len));
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = PySequence_GetItem($input, i);
        if (!item)
            SWIG_fail;
        void* kp = 0;
        int res = SWIG_ConvertPtr(item, &kp, $descriptor(CUDAForcePlugin::CUDAForceKernel*), 0);
        Py_DECREF(item);
        if (!SWIG_IsOK(res) || !kp) {
            PyErr_SetString(PyExc_TypeError, "Expected a sequence of CUDAForceKernel");
            SWIG_fail;
        }
        temp.push_back(*reinterpret_cast<CUDAForcePlugin::CUDAForceKernel*>(kp));
    }
    $1 = &temp;
}

%typemap(out) const std::vector<CUDAForcePlugin::CUDAForceKernel>& {
    $result = PyList_New(static_cast<Py_ssize_t>($1->size()));
    if (!$result)
        SWIG_fail;
    for (size_t i = 0; i < $1->size(); ++i) {
        CUDAForcePlugin::CUDAForceKernel* copy = new CUDAForcePlugin::CUDAForceKernel((*$1)[i]);
        PyObject* obj = SWIG_NewPointerObj(copy, $descriptor(CUDAForcePlugin::CUDAForceKernel*), SWIG_POINTER_OWN);
        if (!obj) {
            delete copy;
            Py_DECREF($result);
            SWIG_fail;
        }
        PyList_SET_ITEM($result, static_cast<Py_ssize_t>(i), obj);
    }
}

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
    system = _platform.system()
    if system == "Windows":
        names = ("OpenMMCUDAForceCUDA.dll",)
    elif system == "Darwin":
        names = ("libOpenMMCUDAForceCUDA.dylib",)
    else:
        names = ("libOpenMMCUDAForceCUDA.so",)
    for name in names:
        path = module_dir / name
        if path.is_file():
            _openmm.Platform.loadPluginLibrary(str(path))


_load_bundled_platform_plugins()
%}
