#ifndef OPENMM_CUDAFORCE_CONVENTIONS_CUH_
#define OPENMM_CUDAFORCE_CONVENTIONS_CUH_

// OpenMM's device-side conventions for a kernel library in internal-order mode
// (README.md, "OpenMM conventions").  OpenMM defines them in the prelude it
// prepends to its own kernels (platforms/cuda/src/kernels/common.cu and the
// compilationDefines of CudaContext.cpp); that prelude is embedded in
// libOpenMMCUDA as strings and not installed, so a library compiled by nvcc
// outside OpenMM cannot include it.  These are the same formulas, checked
// against OpenMM's own forces by tests/test_toy.py.

#include <cuda_runtime.h>

namespace CUDAForcePlugin {

// Force buffer (args->openmmForceBuffer): long long in units of 2^-32 kJ/mol/nm,
// three blocks x | y | z of paddedNumAtoms entries, indexed by internal slot.
// OpenMM's realToFixedPoint.
__device__ inline long long realToFixedPoint(float x) {
    return static_cast<long long>(x*0x100000000);
}

__device__ inline long long realToFixedPoint(double x) {
    return static_cast<long long>(x*0x100000000);
}

template <typename Real>
__device__ inline void addForce(long long* forceBuffer, int paddedNumAtoms, int slot, Real fx, Real fy, Real fz) {
    unsigned long long* buffer = reinterpret_cast<unsigned long long*>(forceBuffer);
    atomicAdd(&buffer[slot], static_cast<unsigned long long>(realToFixedPoint(fx)));
    atomicAdd(&buffer[slot+paddedNumAtoms], static_cast<unsigned long long>(realToFixedPoint(fy)));
    atomicAdd(&buffer[slot+2*paddedNumAtoms], static_cast<unsigned long long>(realToFixedPoint(fz)));
}

// Positions (args->openmmPosq): float4 per internal slot, nm, charge in w.  In
// mixed precision args->openmmPosqCorrection holds the low bits (same layout),
// so posq + posqCorrection is the position to ~48 bits; NULL in single.
__device__ inline double3 loadPosition(const float4* posq, const float4* posqCorrection, int slot) {
    float4 p = posq[slot];
    double3 r = make_double3(p.x, p.y, p.z);
    if (posqCorrection != nullptr) {
        float4 c = posqCorrection[slot];
        r.x += c.x;
        r.y += c.y;
        r.z += c.z;
    }
    return r;
}

// Periodic box (args->boxVectors): nine floats, rows a, b, c, in OpenMM's
// reduced form (a = (ax, 0, 0), b = (bx, by, 0), c = (cx, cy, cz)).  The
// inverse lengths are rounded from double, as OpenMM's invPeriodicBoxSize.
template <typename Real>
struct PeriodicBox {
    Real vec[9];
    Real inverse[3];
};

template <typename Real>
__device__ inline PeriodicBox<Real> loadBox(const float* boxVectors) {
    PeriodicBox<Real> box;
    for (int i = 0; i < 9; i++)
        box.vec[i] = boxVectors[i];
    for (int i = 0; i < 3; i++)
        box.inverse[i] = static_cast<Real>(1.0/static_cast<double>(boxVectors[4*i]));
    return box;
}

// OpenMM's triclinic APPLY_PERIODIC_TO_DELTA (exact for orthorhombic boxes
// too): the minimum image of `delta` when every cutoff is below half the box.
template <typename Real>
__device__ inline void applyPeriodicToDelta(Real& dx, Real& dy, Real& dz, const PeriodicBox<Real>& box) {
    Real scale3 = floor(dz*box.inverse[2]+Real(0.5));
    dx -= scale3*box.vec[6];
    dy -= scale3*box.vec[7];
    dz -= scale3*box.vec[8];
    Real scale2 = floor(dy*box.inverse[1]+Real(0.5));
    dx -= scale2*box.vec[3];
    dy -= scale2*box.vec[4];
    Real scale1 = floor(dx*box.inverse[0]+Real(0.5));
    dx -= scale1*box.vec[0];
}

// Atom order: args->atomIndex[slot] is the System index of the atom in
// internal slot `slot`.  OpenMM permutes slots when it reorders atoms, so
// per-atom identity (parameters, per-atom outputs) always goes through it.
__device__ inline int systemIndex(const int* atomIndex, int slot) {
    return atomIndex[slot];
}

} // namespace CUDAForcePlugin

#endif
