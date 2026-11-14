#ifndef OPENMM_CUDAFORCE_KERNEL_TYPES_H_
#define OPENMM_CUDAFORCE_KERNEL_TYPES_H_

#include "internal/windowsExportCUDAForce.h"
#include <cstdint>

namespace CUDAForcePlugin {

enum {
    // 3 (2026-09-22): `openmmPosqCorrection` appended.  The kernel library and
    // this plugin are built together and the adapter tests the version for
    // EQUALITY, so a mismatched pair fails loudly (error 40) rather than
    // reading a pointer that is not there.
    CUDAKernelAbiVersion = 3,
};

enum CUDAInputLayout {
    CUDAInputLayoutPositions = 0,
    CUDAInputLayoutPositionsBoxVectors = 1,
};

struct CUDAKernelArgs {
    void* openmmPosq;
    void* openmmForceBuffer;
    void* atomIndex;
    void* positions;
    void* boxVectors;
    void* forces;
    void* energy;
    void* stream;
    int32_t numParticles;
    int32_t paddedNumAtoms;
    int32_t includeForces;
    int32_t includeEnergy;
    int32_t usesBoxVectors;
    int32_t abiVersion;
    int32_t structSize;
    int32_t realSize;
    int32_t reserved;
    // ABI 3.  OpenMM's mixed-precision contexts keep the low bits of every
    // position in a second float4 array (`CudaContext::getPosqCorrection()`),
    // so that posq + posqCorrection is the position to ~48 bits; see the
    // developer guide, "Numerical Precision".  It is laid out exactly like
    // `openmmPosq` (float4 per atom, padded_atoms entries, same atom order,
    // reordered with it).  NULL in single precision, where the array is never
    // allocated and there is nothing to recover.
    void* openmmPosqCorrection;
};

typedef int (*CUDAKernelEntryPoint)(const CUDAKernelArgs* args);

} // namespace CUDAForcePlugin

#endif
