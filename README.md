# OpenMM CUDA force plugin

`openmmcudaforce` installs `import openmm_cuda`, the SWIG wrapper and both native
libraries. It loads force-only CUDA shared libraries implementing ABI v3.
Source-string compilation is not supported. Model packages own kernel generation.

Build with a C++17 compiler, CMake, SWIG and CUDA headers/driver libraries available:

```sh
uv build --wheel
uv pip install dist/openmmcudaforce-*.whl
```

The wheel includes its native libraries and uses relative runtime library paths.
It declares OpenMM with its version-matched CUDA 12 platform package for
building and runtime. A compatible CUDA driver is required; this checkout is not.

```python
import openmm_cuda
openmm_cuda.load_cuda_plugin()
force = openmm_cuda.create_cuda_force(
    kernel_library_path="/path/to/kernel.so",
    entrypoint="openmm_cuda_evaluate",
    num_particles=100,
    periodic=True,
)
system.addForce(force)
```

CUDA graphs, the OpenMM stream, atom ordering, single/mixed precision,
serialization and preparation/failure hooks are handled by the plugin. The wheel bundles the ABI headers; use `openmm_cuda.get_include()` as the
compiler include directory and include `CUDAKernelTypes.h`. Kernel libraries must remain
available at their serialized paths. MEL's generated kernels also expose a
failure-latch drain; call `openmm_cuda.drain_kernel_latches` after evaluation.

From an installed wheel, run `python tests/smoke.py` on GPU 5 to check compilation
against bundled headers, force execution, graph replay, precision and serialization.
