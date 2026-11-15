// Edge lists from OpenMM's own neighbour list (README.md, "Edge lists").
// Compiled by CudaContext::createModule, so real4, APPLY_PERIODIC_TO_DELTA and
// the box arguments are OpenMM's own definitions.
//
// Candidate pairs, each unordered pair once:
//   cutoff:    the tiles with exclusions (always including the diagonal ones),
//              the neighbour-list tiles (block x against 32 listed atoms) and
//              the single pairs, i.e. everything OpenMM's nonbonded kernel visits;
//   all pairs: every block pair x <= y.
// visitPairs MODE 0 counts both directions per atom; MODE 1 writes them.

__device__ inline bool withinRadius(const real4* __restrict__ posq, int a, int b, real radius2,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY,
        real4 periodicBoxVecZ) {
    real4 pa = posq[a], pb = posq[b];
    real3 delta = make_real3(pb.x-pa.x, pb.y-pa.y, pb.z-pa.z);
#ifdef USE_PERIODIC
    APPLY_PERIODIC_TO_DELTA(delta)
#endif
    return delta.x*delta.x + delta.y*delta.y + delta.z*delta.z < radius2;
}

__device__ inline void visitPair(int mode, int a, int b, int* __restrict__ rowCount,
        int* __restrict__ rowCursor, int* __restrict__ neighbors) {
    if (mode == 0) {
        atomicAdd(&rowCount[a], 1);
        atomicAdd(&rowCount[b], 1);
    }
    else {
        neighbors[atomicAdd(&rowCursor[a], 1)] = b;
        neighbors[atomicAdd(&rowCursor[b], 1)] = a;
    }
}

#define WITHIN(a, b) ((a) < NUM_ATOMS && (b) < NUM_ATOMS && withinRadius(posq, a, b, radius2, \
        periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ))

// status[0] = 1 when OpenMM's arrays overflowed this step (OpenMM regrows and repeats the step).
extern "C" __global__ void visitPairs(int mode, int allPairs, real radius2, const real4* __restrict__ posq,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY,
        real4 periodicBoxVecZ, const int2* __restrict__ exclusionTiles, int numExclusionTiles,
        const unsigned int* __restrict__ interactionCount, const int* __restrict__ interactingTiles,
        const unsigned int* __restrict__ interactingAtoms, unsigned int maxTiles,
        const int2* __restrict__ singlePairs, unsigned int maxSinglePairs,
        const int* __restrict__ rowStart, int* __restrict__ rowCount, int* __restrict__ rowCursor,
        int* __restrict__ neighbors, long long capacity, int* __restrict__ status) {
    if (mode == 1 && rowStart[PADDED_NUM_ATOMS] > capacity)
        return;
    const long long stride = (long long) blockDim.x*gridDim.x;
    const long long first = (long long) blockIdx.x*blockDim.x+threadIdx.x;
    if (allPairs) {
        const long long numTiles = (long long) NUM_BLOCKS*(NUM_BLOCKS+1)/2;
        for (long long item = first; item < numTiles*TILE_SIZE; item += stride) {
            long long tile = item/TILE_SIZE;
            int y = 0;
            while (tile >= NUM_BLOCKS-y) {
                tile -= NUM_BLOCKS-y;
                y++;
            }
            const int x = y+(int) tile;
            const int a = x*TILE_SIZE+(int) (item%TILE_SIZE);
            for (int b = y*TILE_SIZE; b < (y+1)*TILE_SIZE; b++)
                if ((x != y || b > a) && WITHIN(a, b))
                    visitPair(mode, a, b, rowCount, rowCursor, neighbors);
        }
        return;
    }
    for (long long item = first; item < (long long) numExclusionTiles*TILE_SIZE; item += stride) {
        const int2 tile = exclusionTiles[item/TILE_SIZE];
        const int a = tile.x*TILE_SIZE+(int) (item%TILE_SIZE);
        for (int b = tile.y*TILE_SIZE; b < (tile.y+1)*TILE_SIZE; b++)
            if ((tile.x != tile.y || b > a) && WITHIN(a, b))
                visitPair(mode, a, b, rowCount, rowCursor, neighbors);
    }
    const unsigned int numTiles = interactionCount[0], numPairs = interactionCount[1];
    if (numTiles > maxTiles || numPairs > maxSinglePairs) {
        if (first == 0)
            status[0] = 1;
        return;
    }
    for (long long item = first; item < (long long) numTiles*TILE_SIZE; item += stride) {
        const int x = interactingTiles[item/TILE_SIZE];
        const int b = (int) interactingAtoms[item];
        for (int a = x*TILE_SIZE; a < (x+1)*TILE_SIZE; a++)
            if (WITHIN(a, b))
                visitPair(mode, a, b, rowCount, rowCursor, neighbors);
    }
    for (long long item = first; item < numPairs; item += stride) {
        const int2 pair = singlePairs[item];
        if (WITHIN(pair.x, pair.y))
            visitPair(mode, pair.x, pair.y, rowCount, rowCursor, neighbors);
    }
}

// One block: rowStart = exclusive scan of rowCount (rowStart[PADDED_NUM_ATOMS] = edges),
// rowCursor = rowStart, status[1] = edges (saturated at 2^31-1).
extern "C" __global__ void scanRows(const int* __restrict__ rowCount, int* __restrict__ rowStart,
        int* __restrict__ rowCursor, int* __restrict__ status) {
    __shared__ long long partial[1024];
    const int chunk = (PADDED_NUM_ATOMS+blockDim.x-1)/blockDim.x;
    const int begin = min(PADDED_NUM_ATOMS, (int) threadIdx.x*chunk), end = min(PADDED_NUM_ATOMS, begin+chunk);
    long long sum = 0;
    for (int i = begin; i < end; i++)
        sum += rowCount[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        long long total = 0;
        for (int i = 0; i < blockDim.x; i++) {
            long long count = partial[i];
            partial[i] = total;
            total += count;
        }
        const int edges = (int) min(total, (long long) 0x7fffffff);
        rowStart[PADDED_NUM_ATOMS] = edges;
        rowCursor[PADDED_NUM_ATOMS] = edges;
        status[1] = edges;
    }
    __syncthreads();
    long long offset = partial[threadIdx.x];
    for (int i = begin; i < end; i++) {
        const int start = (int) min(offset, (long long) 0x7fffffff);
        rowStart[i] = start;
        rowCursor[i] = start;
        offset += rowCount[i];
    }
}

// One thread per row: insertion sort, so the order does not depend on the atomics of visitPairs.
extern "C" __global__ void sortRows(const int* __restrict__ rowStart, int* __restrict__ neighbors, long long capacity) {
    if (rowStart[PADDED_NUM_ATOMS] > capacity)
        return;
    for (int row = blockIdx.x*blockDim.x+threadIdx.x; row < PADDED_NUM_ATOMS; row += blockDim.x*gridDim.x) {
        const int begin = rowStart[row], end = rowStart[row+1];
        for (int i = begin+1; i < end; i++) {
            const int value = neighbors[i];
            int j = i-1;
            while (j >= begin && neighbors[j] > value) {
                neighbors[j+1] = neighbors[j];
                j--;
            }
            neighbors[j+1] = value;
        }
    }
}

// Appends one output row (rowBytes, staged by the library's E_output) to a capture ring.
// control = {count, dropped, capacity}.
extern "C" __global__ void appendCaptureRow(const char* __restrict__ stage, char* __restrict__ ring,
        int* __restrict__ control, int rowBytes) {
    const int count = control[0];
    __syncthreads();
    if (count >= control[2]) {
        if (threadIdx.x == 0)
            control[1]++;
        return;
    }
    char* row = ring+(long long) count*rowBytes;
    for (int i = threadIdx.x; i < rowBytes; i += blockDim.x)
        row[i] = stage[i];
    if (threadIdx.x == 0)
        control[0] = count+1;
}
