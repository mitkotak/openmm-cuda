"""Run from outside the checkout after installing the wheel; GPU 5 only."""
import os
from pathlib import Path
import subprocess
import tempfile

os.environ['CUDA_VISIBLE_DEVICES'] = '5'

import numpy as np
import openmm
from openmm import unit
import openmm_cuda


def main():
    assert 'site-packages' in openmm_cuda.__file__, openmm_cuda.__file__
    assert openmm_cuda.CUDAKernelAbiVersion == 3
    openmm_cuda.load_cuda_plugin()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / 'force.cu'
        source.write_text('''
#include "CUDAKernelTypes.h"
#include <cuda_runtime.h>
using namespace CUDAForcePlugin;
__global__ void force_kernel(const float* positions, float* forces, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { forces[i] = -positions[i]; }
}
extern "C" int openmm_cuda_evaluate(const CUDAKernelArgs* args) {
    if (args->abiVersion != CUDAKernelAbiVersion) { return 40; }
    force_kernel<<<1, 32, 0, static_cast<cudaStream_t>(args->stream)>>>(
        static_cast<const float*>(args->positions), static_cast<float*>(args->forces), 3 * args->numParticles);
    return int(cudaGetLastError());
}
''')
        library = root / 'force.so'
        headers = openmm_cuda.get_include()
        subprocess.run([os.environ.get('NVCC', '/usr/bin/nvcc'), '-shared', '-Xcompiler', '-fPIC',
                        '-I', str(headers), str(source), '-o', str(library)], check=True)
        positions = np.array([[.1, .2, .3], [.4, .5, .6]])
        for precision in ('single', 'mixed'):
            for graphs in (False, True):
                system = openmm.System()
                for _ in positions: system.addParticle(1)
                system.addForce(openmm_cuda.create_cuda_force(
                    kernel_library_path=library, num_particles=2, use_cuda_graphs=graphs))
                serialized = openmm.XmlSerializer.serialize(system)
                system = openmm.XmlSerializer.deserialize(serialized)
                assert openmm.XmlSerializer.serialize(system) == serialized
                integrator = openmm.VerletIntegrator(.001)
                context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName('CUDA'),
                                         {'Precision': precision, 'DeviceIndex': '0'})
                context.setPositions(positions)
                for _ in range(2):
                    forces = context.getState(getForces=True).getForces(asNumpy=True)
                    np.testing.assert_allclose(forces.value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
                                               -positions, rtol=1e-6, atol=1e-7)
                del context, integrator
        print('ABI v3, force execution, graphs, precision and serialization passed')


if __name__ == '__main__':
    main()
