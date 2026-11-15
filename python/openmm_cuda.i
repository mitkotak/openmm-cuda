%module(directors="1") openmm_cuda

%include "factory.i"
%import(module="openmm") "swig/OpenMMSwigHeaders.i"
%include "swig/typemaps.i"
%include <std_string.i>
%include <std_vector.i>

%{
#include "CUDAForce.h"
#include "CUDAKernelTypes.h"
#include "OpenMM.h"
#include "OpenMMAmoeba.h"
#include "OpenMMDrude.h"
#include "openmm/RPMDIntegrator.h"
#include "openmm/RPMDMonteCarloBarostat.h"
%}

%template(CUDAForceStringVector) std::vector<std::string>;
%template(CUDAForceDoubleVector) std::vector<double>;
%template(CUDAForceLongLongVector) std::vector<long long>;

%feature("director") CUDAForcePlugin::CUDAKernelBuilder;
// A Python exception raised in a builder becomes an OpenMMException in C++.
%feature("director:except") {
    if ($error != NULL) {
        PyObject *type, *value, *traceback;
        PyErr_Fetch(&type, &value, &traceback);
        PyObject* text = value != NULL ? PyObject_Str(value) : NULL;
        std::string message = "CUDAForce: the kernel builder raised";
        if (text != NULL && PyUnicode_Check(text))
            message += std::string(": ") + PyUnicode_AsUTF8(text);
        Py_XDECREF(text);
        Py_XDECREF(type);
        Py_XDECREF(value);
        Py_XDECREF(traceback);
        throw OpenMM::OpenMMException(message);
    }
}

%exception {
    try {
        $action
    } catch (std::exception &e) {
        PyErr_SetString(PyExc_Exception, const_cast<char*>(e.what()));
        return NULL;
    }
}

#define OPENMM_EXPORT_CUDAFORCE
%ignore CUDAForcePlugin::findParameter;
%include "CUDAKernelTypes.h"

namespace CUDAForcePlugin {

struct CUDADeviceFacts {
    int deviceIndex;
    int computeCapability;
    int multiprocessors;
    std::string deviceName;
    std::string precision;
    int numParticles;
    bool periodic;
};

class CUDAKernelBuilder {
public:
    virtual ~CUDAKernelBuilder();
    virtual std::string build(const CUDAForcePlugin::CUDADeviceFacts& facts) = 0;
};

class CUDAForce : public OpenMM::Force {
public:
    CUDAForce(const std::string& kernelLibraryPath, const std::string& kernelEntryPoint,
              CUDAForcePlugin::CUDAInputLayout inputLayout, int numParticles);
    CUDAForce(CUDAForcePlugin::CUDAKernelBuilder* builder, const std::string& kernelEntryPoint,
              CUDAForcePlugin::CUDAInputLayout inputLayout, int numParticles);

    const std::string& getKernelLibraryPath() const;
    const std::string& getKernelEntryPoint() const;
    CUDAForcePlugin::CUDAInputLayout getInputLayout() const;
    int getNumParticles() const;

    void setParametersFile(const std::string& path);
    const std::string& getParametersFile() const;

    void setUsesPeriodicBoundaryConditions(bool periodic);
    bool usesPeriodicBoundaryConditions() const;

    void setOutputsForces(bool outputsForces);
    bool getOutputsForces() const;

    void setUseCudaGraphs(bool useCudaGraphs);
    bool getUseCudaGraphs() const;

    void setUseOpenMMInternalOrder(bool useInternalOrder);
    bool getUseOpenMMInternalOrder() const;

    std::string getKernelLibraryPathInContext(OpenMM::Context& context) const;
    std::vector<std::string> getOutputNames(OpenMM::Context& context) const;
    std::string getOutputUnits(OpenMM::Context& context, const std::string& name) const;
    int getOutputKind(OpenMM::Context& context, const std::string& name) const;
    std::vector<double> getOutput(OpenMM::Context& context, const std::string& name) const;
    void startCapture(OpenMM::Context& context, const std::string& name, int capacity) const;
    void stopCapture(OpenMM::Context& context, const std::string& name) const;
    std::vector<double> drainCapture(OpenMM::Context& context, const std::string& name) const;
    void drainLatches(OpenMM::Context& context) const;
    std::vector<long long> getScratchBytes(OpenMM::Context& context) const;
    std::vector<long long> getNeighborCapacities(OpenMM::Context& context) const;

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
