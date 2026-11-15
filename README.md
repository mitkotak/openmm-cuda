# OpenMM CUDA force plugin

`openmmcudaforce` (`import openmm_cuda`) runs any stream of CUDA kernels as an
OpenMM force on OpenMM's CUDA platform. A model package supplies either

- a **prebuilt kernel library** (a shared object + entry point name), or
- a **builder**: an object whose `build(facts)` returns the library for the
  Context's device (see "Builders").

The plugin owns the OpenMM side: atom order, single/mixed precision, CUDA
graphs, parameters (safetensors), scratch buffers, edge lists from OpenMM's
own neighbour list, named outputs and their per-step capture, failure latches
and serialization. Nothing here is specific to one model;
`examples/lennard_jones` is a complete toy model on this ABI.

```sh
uv build --wheel && uv pip install dist/openmmcudaforce-*.whl
```

```python
import openmm_cuda
force = openmm_cuda.create_cuda_force(
    builder=MyBuilder(),                 # or kernel_library_path="/path/lib.so"
    entrypoint="my_model",
    num_particles=n,
    parameters_file="weights.safetensors",
    periodic=True,
    use_openmm_internal_order=True,
)
system.addForce(force)
...
openmm_cuda.observables(context, "atom_energy")          # {name: ndarray}
force.startCapture(context, "dipole", 1000)               # device ring, one row per step
rows = openmm_cuda.drain_capture(context, force, "dipole")
```

## Kernel library ABI (version 4)

`openmm_cuda.get_include()` holds `CUDAKernelTypes.h` (the ABI, the
reference for every field) and `OpenMMConventions.cuh` (device helpers).
The plugin and the library compare `CUDAKernelArgs::abiVersion` with
`CUDAKernelAbiVersion` for **equality** (and `structSize`); a skewed pair
fails loudly.

A library exports, for entry point `E` (all `extern "C"`):

| symbol | when | contract |
|---|---|---|
| `E(args)` | every evaluation, on `args->stream`, graph-capturable | required; 0 = success |
| `E_preload()` | once, before the first evaluation | optional |
| `E_neighbors(radii, max)` | once, at Context creation | radii (nm) of the edge lists wanted, 0 = all pairs; returns count |
| `E_scratch(args, bytes, max)` | every evaluation, outside capture, before `E_prepare` | bytes per scratch buffer; returns count |
| `E_prepare(args)` | every evaluation, outside capture | 0 ok, 1 = recapture the graph, else error |
| `E_outputs(&count)` + `E_output(i, dst, args)` | on request / every captured step | outputs table and writer |
| `E_latches(bits, msg, bytes)` | host, after a latch fired | text for latch bits |

`args` gives OpenMM's arrays in its internal order (`openmmPosq`,
`openmmPosqCorrection` in mixed precision, `openmmForceBuffer` 32.32 fixed
point, `atomIndex`), the box (`boxVectors`, nine floats, rows), an `energy`
float, the parameters, scratch, edge lists and the latch word. With
`use_openmm_internal_order=False` the library instead reads System-order
`positions` and writes System-order `forces`, which the plugin scatters.

**Parameters.** `parameters_file` is a [safetensors](https://github.com/huggingface/safetensors)
file. The plugin uploads every tensor (256-byte aligned) once and passes
`args->parameters` (`name, data, dtype, rank, shape, nbytes`);
`findParameter(args, "name")` looks one up. Malformed files raise.

**Scratch: capacity / regrow.** `E_scratch` reports the bytes each buffer
needs given the current args (e.g. from an edge list's capacity). The plugin
grows a buffer that is too small (never shrinks), zero-fills it and recaptures
the CUDA graph. Contents are not preserved across a regrow.
`force.getScratchBytes(context)` reports the sizes.

**Outputs.** `E_outputs` returns static rows `{name, dtype (F32/F64/I32),
kind, units}`; kind is scalar, per-atom (System order), vector (3) or 3x3
(row-major). `E_output(i, dst, args)` writes output `i` of the last
evaluation to the device pointer `dst` on `args->stream` and must be
graph-capturable. `force.getOutput(context, name)` and
`openmm_cuda.observables(context, *names)` read them;
`force.startCapture(context, name, capacity)` appends the output of every
force evaluation to a device ring that `drainCapture` empties (it raises when
rows were dropped by a full ring).

**Latches.** `args->latch` is one word of host-mapped memory. A kernel
reports a failure with `atomicOr(args->latch, bit)`. After every evaluation
(and in `force.drainLatches(context)`, which synchronizes first) the plugin
reads it, clears it, and raises `OpenMMException` with `E_latches`' text.

## Edge lists

For each radius `E_neighbors` asks for (at most four), the plugin hands the
library a `CUDANeighborList` before every evaluation:

- every ordered pair `(i, j)`, `i != j`, of OpenMM **internal slots** with
  `|r_j - r_i| < radius` (minimum image when periodic, OpenMM's
  `APPLY_PERIODIC_TO_DELTA`); radius 0 = all pairs (gas phase);
- CSR: the neighbours of slot `i` are `neighbors[rowStart[i] .. rowStart[i+1])`,
  ascending; `rowStart` has `paddedNumAtoms + 1` entries, padding slots have
  empty rows; the edge count is `rowStart[paddedNumAtoms] <= capacity`;
- device memory, rebuilt by the plugin on the evaluation stream.

With finite radii the force registers an interaction at the largest radius on
OpenMM's `NonbondedUtilities` (neighbour list with padding on), and one
plugin kernel compacts OpenMM's exclusion tiles, interacting tiles and single
pairs into the lists. An overflow of OpenMM's arrays or of an edge list (the
plugin regrows it to 1.2x the count, and the scratch protocol runs again)
makes OpenMM repeat the evaluation. `force.getNeighborCapacities(context)`
reports the capacities. Use `atomIndex` to map slots to System indices.

## OpenMM conventions (`OpenMMConventions.cuh`)

The formulas OpenMM's own kernels use, for libraries compiled outside OpenMM:
`addForce` (fixed-point accumulation into `openmmForceBuffer`), `loadPosition`
(posq + mixed-precision correction), `loadBox` / `applyPeriodicToDelta`
(reduced-form triclinic minimum image), `systemIndex` (slot -> System index).

## Builders

A builder has `build(facts)`; `facts` carries `deviceIndex`,
`computeCapability`, `multiprocessors`, `deviceName`, `precision`,
`numParticles` and `periodic`. It returns either a path to a built library or
`(sources, include_dirs[, flags])`, which the plugin compiles through
`openmm_cuda.build`. A builder force cannot be serialized (serialize a force
on `force.getKernelLibraryPathInContext(context)` instead); the builder must
outlive the force's Contexts.

## Python helpers

- `openmm_cuda.build(sources, include_dirs, compute_capability=, flags=)`:
  nvcc (`OPENMM_CUDA_NVCC` or `PATH`), `-arch=sm_XY`, cached by content of
  sources, headers, flags and nvcc version (`pytools.persistent_dict`).
- `assert_reduced_form_box(vectors)`, `assert_minimum_image_box(vectors, cutoff)`.
- `openmm_cuda.openmmml.register_ml_potential(name, add_forces)`: register a
  compiled potential with OpenMM-ML's `MLPotential(name)`.
- `observables(context, *names)`, `drain_capture(context, force, name)`.

## Tests

With the wheel installed in the checkout's venv, on one GPU:

```sh
.venv/bin/pytest tests/test_toy.py   # toy LJ vs OpenMM's NonbondedForce, every ABI part
.venv/bin/python tests/smoke.py      # bundled headers, graphs, precision, serialization
```

Kernel libraries must stay available at their serialized paths.
Double-precision Contexts are refused (libraries are float32).
