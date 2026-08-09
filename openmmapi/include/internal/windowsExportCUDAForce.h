#ifndef OPENMM_CUDAFORCE_WINDOWS_EXPORT_H_
#define OPENMM_CUDAFORCE_WINDOWS_EXPORT_H_

#if defined(_WIN32)
    #if defined(CUDAFORCE_BUILDING_SHARED_LIBRARY)
        #define OPENMM_EXPORT_CUDAFORCE __declspec(dllexport)
    #else
        #define OPENMM_EXPORT_CUDAFORCE __declspec(dllimport)
    #endif
#else
    #define OPENMM_EXPORT_CUDAFORCE
#endif

#endif
