# OpenMM-CUDA

```python
import openmm_cuda
from pathlib import Path

kernels = openmm_cuda.CUDAForceKernelVector()
kernels.append(openmm_cuda.CUDAForceKernel("stage_a", 64, 1, 1, 256, 1, 1, 0))
kernels.append(openmm_cuda.CUDAForceKernel("stage_b", 64, 1, 1, 256, 1, 1, 0))

force = openmm_cuda.CUDAForce(
    Path("model.cu").read_text(),
    kernels,
    system.getNumParticles(),
)
force.setUsesPeriodicBoundaryConditions(True)
system.addForce(force)
```
