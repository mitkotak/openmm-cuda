// A toy second model on ABI v4: Lennard-Jones with Lorentz-Berthelot mixing,
// truncated at LJ_CUTOFF_NM (0 = all pairs, no periodicity).  It uses every
// part of the ABI: parameters (sigma, epsilon per atom from safetensors), two
// edge lists (the LJ cutoff and CONTACT_NM), scratch whose size follows the
// edge capacity (regrown with it), two outputs, a failure latch, and
// OpenMM's internal order through OpenMMConventions.cuh.
#include "CUDAKernelTypes.h"
#include "OpenMMConventions.cuh"
#include <cuda_runtime.h>
#include <cstdio>

#ifndef LJ_CUTOFF_NM
#define LJ_CUTOFF_NM 0.9
#endif
#ifndef CONTACT_NM
#define CONTACT_NM 0.4
#endif

using namespace CUDAForcePlugin;

namespace {

// `args` is a by-value copy: only its device pointers and scalars may be used
// here (parameters, scratch and neighborLists are host tables).
__global__ void pairs(const CUDAKernelArgs args, const int* rowStart, const int* neighbors,
        const float* sigma, const float* epsilon, float* edgeEnergy, float* atomEnergy) {
    const int slot = blockIdx.x*blockDim.x+threadIdx.x;
    if (slot >= args.numParticles)
        return;
    const float4* posq = static_cast<const float4*>(args.openmmPosq);
    const float4* correction = static_cast<const float4*>(args.openmmPosqCorrection);
    const int* atomIndex = static_cast<const int*>(args.atomIndex);
    const int i = systemIndex(atomIndex, slot);
    const double3 ri = loadPosition(posq, correction, slot);
    PeriodicBox<double> box;
    if (args.boxVectors != nullptr)
        box = loadBox<double>(static_cast<const float*>(args.boxVectors));
    double energy = 0, fx = 0, fy = 0, fz = 0;
    for (int e = rowStart[slot]; e < rowStart[slot+1]; e++) {
        const int other = neighbors[e];
        const int j = systemIndex(atomIndex, other);
        const double3 rj = loadPosition(posq, correction, other);
        double dx = rj.x-ri.x, dy = rj.y-ri.y, dz = rj.z-ri.z;
        if (args.boxVectors != nullptr)
            applyPeriodicToDelta(dx, dy, dz, box);
        const double r2 = dx*dx+dy*dy+dz*dz;
        const double s = 0.5*(sigma[i]+sigma[j]), eps = sqrt((double) epsilon[i]*epsilon[j]);
        const double s6 = s*s*s*s*s*s/(r2*r2*r2);
        const double pair = 4*eps*(s6*s6-s6);
        const double dEdrOverR = 4*eps*(-12*s6*s6+6*s6)/r2;   // (dE/dr)/r
        edgeEnergy[e] = (float) pair;
        energy += pair;
        // F_i = -dE/dr_i = (dE/dr)/r * (r_j - r_i)
        fx += dEdrOverR*dx;
        fy += dEdrOverR*dy;
        fz += dEdrOverR*dz;
    }
    if (!isfinite(energy) || !isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
        atomicOr(args.latch, 1u);
        return;
    }
    atomEnergy[slot] = (float) (0.5*energy);
    if (args.includeForces)
        addForce(static_cast<long long*>(args.openmmForceBuffer), args.paddedNumAtoms, slot, fx, fy, fz);
    if (args.includeEnergy)
        atomicAdd(static_cast<float*>(args.energy), (float) (0.5*energy));
}

// Output 0: atom_energy (System order); output 1: contacts (row lengths of the contact list).
__global__ void writeOutput(const CUDAKernelArgs args, int index, const float* atomEnergy,
        const int* contactRows, void* destination) {
    const int slot = blockIdx.x*blockDim.x+threadIdx.x;
    if (slot >= args.numParticles)
        return;
    const int i = systemIndex(static_cast<const int*>(args.atomIndex), slot);
    if (index == 0)
        static_cast<float*>(destination)[i] = atomEnergy[slot];
    else
        static_cast<int*>(destination)[i] = contactRows[slot+1]-contactRows[slot];
}

const CUDAKernelOutput kOutputs[] = {
    {"atom_energy", CUDAKernelFloat32, CUDAKernelOutputPerAtom, "kJ/mol"},
    {"contacts", CUDAKernelInt32, CUDAKernelOutputPerAtom, "1"},
};

const float* parameter(const CUDAKernelArgs* args, const char* name) {
    const CUDAKernelParameter* p = findParameter(args, name);
    if (p == nullptr || p->dtype != CUDAKernelFloat32 || p->rank != 1 || p->shape[0] != args->numParticles)
        return nullptr;
    return static_cast<const float*>(p->data);
}

} // namespace

extern "C" int lennard_jones_neighbors(double* radii, int32_t maxLists) {
    if (maxLists < 2)
        return -1;
    radii[0] = LJ_CUTOFF_NM;
    radii[1] = LJ_CUTOFF_NM > 0 && CONTACT_NM > LJ_CUTOFF_NM ? LJ_CUTOFF_NM : CONTACT_NM;
    return 2;
}

// scratch 0: one float per edge of the LJ list; scratch 1: one float per atom.
extern "C" int lennard_jones_scratch(const CUDAKernelArgs* args, int64_t* bytes, int32_t maxBuffers) {
    if (maxBuffers < 2)
        return -1;
    bytes[0] = 4*args->neighborLists[0].capacity;
    bytes[1] = 4*(int64_t) args->paddedNumAtoms;
    return 2;
}

extern "C" int lennard_jones(const CUDAKernelArgs* args) {
    if (args->abiVersion != CUDAKernelAbiVersion || args->structSize != (int32_t) sizeof(CUDAKernelArgs))
        return 40;
    const float* sigma = parameter(args, "sigma");
    const float* epsilon = parameter(args, "epsilon");
    if (sigma == nullptr || epsilon == nullptr || args->numScratch != 2 || args->numNeighborLists != 2)
        return 41;
    cudaStream_t stream = static_cast<cudaStream_t>(args->stream);
    float* atomEnergy = static_cast<float*>(args->scratch[1]);
    cudaMemsetAsync(atomEnergy, 0, args->scratchBytes[1], stream);
    if (args->includeEnergy)
        cudaMemsetAsync(args->energy, 0, sizeof(float), stream);
    const CUDANeighborList& list = args->neighborLists[0];
    pairs<<<(args->numParticles+127)/128, 128, 0, stream>>>(*args, list.rowStart, list.neighbors, sigma, epsilon,
            static_cast<float*>(args->scratch[0]), atomEnergy);
    return (int) cudaGetLastError();
}

extern "C" const CUDAKernelOutput* lennard_jones_outputs(int32_t* count) {
    *count = 2;
    return kOutputs;
}

extern "C" int lennard_jones_output(int32_t index, void* destination, const CUDAKernelArgs* args) {
    if (index < 0 || index > 1)
        return 1;
    writeOutput<<<(args->numParticles+127)/128, 128, 0, static_cast<cudaStream_t>(args->stream)>>>(
            *args, index, static_cast<const float*>(args->scratch[1]), args->neighborLists[1].rowStart, destination);
    return (int) cudaGetLastError();
}

extern "C" void lennard_jones_latches(uint32_t bits, char* message, int32_t bytes) {
    if (bits & 1u)
        snprintf(message, bytes, "lennard_jones: non-finite pair energy or force (overlapping atoms?)");
}
