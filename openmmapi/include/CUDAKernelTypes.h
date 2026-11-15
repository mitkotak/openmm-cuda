#ifndef OPENMM_CUDAFORCE_KERNEL_TYPES_H_
#define OPENMM_CUDAFORCE_KERNEL_TYPES_H_

// The kernel-library ABI of CUDAForce (README.md, "Kernel library ABI").
//
// A kernel library is a shared object exporting `E` (the entry point named on
// the force) and, optionally, the hooks `E_preload`, `E_neighbors`,
// `E_prepare`, `E_scratch`, `E_outputs` + `E_output` and `E_latches`.  The plugin and the library test
// `abiVersion` for EQUALITY: a skewed pair fails loudly instead of reading a
// field that is not there.

#include "internal/windowsExportCUDAForce.h"
#include <cstdint>
#include <cstring>

namespace CUDAForcePlugin {

enum {
    // 4 (2026-11-14): parameters (safetensors), scratch buffers with a
    // capacity / regrow protocol, a named outputs table, error latches,
    // edge lists built from OpenMM's own neighbour list.
    CUDAKernelAbiVersion = 4,
    // Most scratch buffers a library may request.
    CUDAKernelMaxScratch = 16,
    // Most dimensions of one parameter tensor.
    CUDAKernelMaxRank = 8,
    // Most edge lists (radii) a library may request.
    CUDAKernelMaxNeighborLists = 4,
};

enum CUDAInputLayout {
    CUDAInputLayoutPositions = 0,
    CUDAInputLayoutPositionsBoxVectors = 1,
};

// Element types of parameters and outputs (safetensors' dtype names in brackets).
enum CUDAKernelDType {
    CUDAKernelFloat32 = 0,   // F32
    CUDAKernelFloat64 = 1,   // F64
    CUDAKernelInt32 = 2,     // I32
    CUDAKernelInt64 = 3,     // I64
    CUDAKernelFloat16 = 4,   // F16
    CUDAKernelBFloat16 = 5,  // BF16
    CUDAKernelInt8 = 6,      // I8
    CUDAKernelUInt8 = 7,     // U8
    CUDAKernelInt16 = 8,     // I16
    CUDAKernelUInt16 = 9,    // U16
    CUDAKernelUInt32 = 10,   // U32
    CUDAKernelUInt64 = 11,   // U64
    CUDAKernelBool = 12,     // BOOL
};

// Shapes of an output: one value, one per particle (System order), three, or
// a row-major 3 x 3.
enum CUDAKernelOutputKind {
    CUDAKernelOutputScalar = 0,
    CUDAKernelOutputPerAtom = 1,
    CUDAKernelOutputVector = 2,
    CUDAKernelOutputMatrix3x3 = 3,
};

// One row of the table `E_outputs` returns.  Static storage in the library.
struct CUDAKernelOutput {
    const char* name;
    int32_t dtype;   // CUDAKernelFloat32, CUDAKernelFloat64 or CUDAKernelInt32
    int32_t kind;    // CUDAKernelOutputKind
    const char* units;
};

// One tensor of the force's safetensors file, resident on the device.
struct CUDAKernelParameter {
    const char* name;
    const void* data;   // device pointer, 256-byte aligned
    int32_t dtype;      // CUDAKernelDType
    int32_t rank;
    int64_t shape[CUDAKernelMaxRank];
    int64_t nbytes;
};

// One edge list (README.md, "Edge lists"): every ordered pair (i, j), i != j,
// of OpenMM internal slots with |r_j - r_i| < radius (minimum image when
// periodic), as CSR rows: the neighbours of slot i are
// neighbors[rowStart[i] .. rowStart[i + 1]), ascending.  rowStart has
// paddedNumAtoms + 1 entries (padding slots have empty rows); the edge count
// is rowStart[paddedNumAtoms], at most `capacity`.  Device memory, rebuilt by
// the plugin before every evaluation.
struct CUDANeighborList {
    double radius;               // nm; 0 = all pairs
    const int32_t* rowStart;
    const int32_t* neighbors;
    int64_t capacity;
};

struct CUDAKernelArgs {
    int32_t abiVersion;
    int32_t structSize;
    // OpenMM's arrays, in OpenMM's current internal atom order.
    void* openmmPosq;             // float4 per atom (nm, charge in w), paddedNumAtoms entries
    void* openmmPosqCorrection;   // mixed precision: low bits of posq (same layout); NULL in single
    void* openmmForceBuffer;      // long long, 32.32 fixed point, x | y | z blocks of paddedNumAtoms
    void* atomIndex;              // int per internal slot: the System index of that atom
    // System-order compatibility buffers (unused in internal-order mode).
    void* positions;              // real[3 * numParticles], nm
    void* forces;                 // real[3 * numParticles], kJ/mol/nm (or dE/dx, see setOutputsForces)
    void* boxVectors;             // real[9], nm, rows = box vectors; NULL without a box layout
    void* energy;                 // real[1], kJ/mol
    void* stream;                 // CUstream every launch goes to (captured into a CUDA graph)
    int32_t numParticles;
    int32_t paddedNumAtoms;
    int32_t includeForces;
    int32_t includeEnergy;
    int32_t usesBoxVectors;
    int32_t realSize;             // sizeof(real): 4 (double contexts are refused)
    // Parameters: the force's safetensors file (setParametersFile), on the device.
    const CUDAKernelParameter* parameters;
    int32_t numParameters;
    // Scratch: the buffers `E_scratch` asked for (zero-filled when (re)allocated).
    int32_t numScratch;
    void* const* scratch;
    const int64_t* scratchBytes;
    // Edge lists: one per radius `E_neighbors` asked for, in its order.
    int32_t numNeighborLists;
    const CUDANeighborList* neighborLists;
    // Failure latch (README.md, "Latches"): one word of host-mapped device
    // memory per Context.  A kernel reports a failure with atomicOr of a
    // nonzero bit; the plugin reads the word after every evaluation, raises
    // OpenMMException (with E_latches' text) and clears it.
    uint32_t* latch;
};

// The parameter called `name`, or NULL.
inline const CUDAKernelParameter* findParameter(const CUDAKernelArgs* args, const char* name) {
    for (int32_t i = 0; i < args->numParameters; ++i)
        if (std::strcmp(args->parameters[i].name, name) == 0)
            return &args->parameters[i];
    return nullptr;
}

// Required.  One evaluation on args->stream; 0 = success.
typedef int (*CUDAKernelEntryPoint)(const CUDAKernelArgs* args);
// Optional `E_preload()`: once, before the first evaluation.
typedef int (*CUDAKernelPreload)();
// Optional `E_neighbors(radii, maxLists)`: once, at Context creation.  Writes
// the radii (nm, 0 = all pairs) of the edge lists the library wants and
// returns how many (<= maxLists), or < 0 on error.
typedef int (*CUDAKernelNeighbors)(double* radii, int32_t maxLists);
// Optional `E_prepare(args)`: every evaluation, outside graph capture, after
// the scratch buffers are sized.  0 = ok, 1 = device pointers baked into the
// last captured graph changed (the plugin recaptures), anything else = error.
typedef int (*CUDAKernelPrepare)(const CUDAKernelArgs* args);
// Optional `E_scratch(args, bytes, maxBuffers)`: every evaluation, outside
// capture, before prepare.  Writes the bytes each scratch buffer needs and
// returns how many buffers (<= maxBuffers), or < 0 on error.  The plugin grows
// a buffer when the requirement exceeds it (never shrinks), zero-fills it and
// recaptures; contents are not preserved across a regrow.
typedef int (*CUDAKernelScratch)(const CUDAKernelArgs* args, int64_t* bytes, int32_t maxBuffers);
// Optional `E_outputs(count)`: the outputs table (static storage).
typedef const CUDAKernelOutput* (*CUDAKernelOutputs)(int32_t* count);
// Required with E_outputs: `E_output(index, destination, args)` writes output
// `index` of the last evaluation to the device pointer `destination` on
// args->stream, graph-capturable (it is captured for CUDAForce::startCapture).
typedef int (*CUDAKernelOutputWriter)(int32_t index, void* destination, const CUDAKernelArgs* args);
// Optional `E_latches(bits, message, bytes)`: host only.  Writes the text of
// the failures in `bits` (the latch word's value) to `message`.
typedef void (*CUDAKernelLatches)(uint32_t bits, char* message, int32_t bytes);

} // namespace CUDAForcePlugin

#endif
