# OpenMM-CUDA

OpenMM plugin for loading CUDA kernel source via `CUDAForce`.

## Building from Source

```bash
git clone https://github.com/mitkotak/openmm-cuda.git
cd openmm-cuda
micromamba create -f environment.yml -y
micromamba activate openmm-cuda
cmake -S . -B build \
  -DOPENMM_DIR="$CONDA_PREFIX" \
  -DPYTHON_EXECUTABLE="$(which python)" \
  -DSWIG_EXECUTABLE="$(which swig)" \
  -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX"
cmake --build build --target install --parallel
cmake --build build --target PythonInstall --parallel
```

## Lennard-Jones example

```python
import math
import numpy as np
import openmm as mm
import openmm_cuda
from openmm import unit

sigma = 0.34          # nm
epsilon = 0.994       # kJ/mol
num_particles = 64
box_size = 3.0           # nm
threads_per_block = 256
particle_mass = 39.948   # amu

positions = np.random.default_rng(0).uniform(
    0.05 * box_size, 0.95 * box_size, (num_particles, 3))

LJ_kernel = f"""
extern "C" __global__
void computeLJ(const float* __restrict__ positions, const float* __restrict__ boxVectors,
        float* __restrict__ forces, int numParticles, int includeForces, int usesPeriodic) {{
    (void) boxVectors; (void) includeForces; (void) usesPeriodic;
    const float sigma = {sigma}f, epsilon = {epsilon}f;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < numParticles; i += blockDim.x*gridDim.x) {{
        float3 ri = make_float3(positions[3*i], positions[3*i+1], positions[3*i+2]);
        for (int j = i+1; j < numParticles; j++) {{
            float3 rj = make_float3(positions[3*j], positions[3*j+1], positions[3*j+2]);
            float3 delta = make_float3(rj.x-ri.x, rj.y-ri.y, rj.z-ri.z);
            float r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
            if (r2 == 0.0f) continue;
            float invR2 = 1.0f/r2;
            float sig2 = (sigma*sigma)*invR2;
            float sig6 = sig2*sig2*sig2;
            float dEdR = (4.0f*epsilon)*sig6*(12.0f*sig6 - 6.0f)*invR2;
            atomicAdd(&forces[3*i],   -delta.x*dEdR);
            atomicAdd(&forces[3*i+1], -delta.y*dEdR);
            atomicAdd(&forces[3*i+2], -delta.z*dEdR);
            atomicAdd(&forces[3*j],    delta.x*dEdR);
            atomicAdd(&forces[3*j+1],  delta.y*dEdR);
            atomicAdd(&forces[3*j+2],  delta.z*dEdR);
        }}
    }}
}}
"""

system = mm.System()
for _ in range(num_particles):
    system.addParticle(particle_mass)

reference_force = mm.NonbondedForce()
reference_force.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
for _ in range(num_particles):
    reference_force.addParticle(0.0, sigma, epsilon)

cuda_force = openmm_cuda.CUDAForce(LJ_kernel, [
    openmm_cuda.CUDAForceKernel(
        "computeLJ", math.ceil(num_particles / threads_per_block), 1, 1, threads_per_block, 1, 1, 0),
], num_particles)

positions_nm = [mm.Vec3(*xyz) for xyz in positions] * unit.nanometer
force_arrays = []
for force in (cuda_force, reference_force):
    system.addForce(force)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("CUDA"), {"Precision": "single"})
    context.setPositions(positions_nm)
    force_arrays.append(
        context.getState(getForces=True).getForces(asNumpy=True)
        .value_in_unit(unit.kilojoules_per_mole / unit.nanometer))
    del context
    system.removeForce(0)

np.testing.assert_allclose(force_arrays[0], force_arrays[1], rtol=5e-5, atol=1e-5)
```
