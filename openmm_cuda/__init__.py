"""CUDA kernel libraries as OpenMM forces (README.md, "Kernel library ABI").

A model package supplies either a compiled kernel library (``.so`` + entry
point) or a builder that compiles one for the Context's device; this package
owns the OpenMM side: atom order, precision, CUDA graphs, parameters,
scratch, edge lists, outputs, captures and failure latches.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openmm import Platform as _Platform

from . import _wrapper
from .box import assert_minimum_image_box, assert_reduced_form_box
from .build import build, device_compute_capability

CUDAForce = _wrapper.CUDAForce
CUDADeviceFacts = _wrapper.CUDADeviceFacts
CUDAKernelBuilder = _wrapper.CUDAKernelBuilder
CUDAInputLayoutPositions = _wrapper.CUDAInputLayoutPositions
CUDAInputLayoutPositionsBoxVectors = _wrapper.CUDAInputLayoutPositionsBoxVectors
CUDAKernelAbiVersion = _wrapper.CUDAKernelAbiVersion

DEFAULT_ENTRYPOINT = "openmm_cuda_evaluate"
_DEFAULT_PLUGIN_DIR = Path(__file__).resolve().parent / "lib"
_loaded_plugin_dirs: set[Path] = set()
# shortcut: builders live for the process (a Context may outlive the Python force object).
_builders: list = []


def load_cuda_plugin(plugin_dir: str | Path | None = None) -> tuple[str, ...]:
    directory = _DEFAULT_PLUGIN_DIR if plugin_dir is None else Path(plugin_dir).resolve()
    if directory in _loaded_plugin_dirs:
        return ()
    paths = tuple(_Platform.loadPluginsFromDirectory(str(directory)))
    failures = [failure for failure in _Platform.getPluginLoadFailures()
                if "OpenMMCUDAForce" in failure]
    if failures:
        raise ImportError("OpenMM CUDA plugin failed to load: " + "; ".join(failures))
    _loaded_plugin_dirs.add(directory)
    return paths


def default_plugin_directory() -> Path:
    return _DEFAULT_PLUGIN_DIR


def get_include() -> Path:
    """``CUDAKernelTypes.h`` (the ABI) and ``OpenMMConventions.cuh`` (device helpers)."""
    return Path(__file__).resolve().parent / "include"


_FACTS = ("deviceIndex", "computeCapability", "multiprocessors", "deviceName", "precision",
          "numParticles", "periodic")


class _Builder(CUDAKernelBuilder):
    """Adapts a Python builder (README.md, "Builders") to the C++ contract."""

    def __init__(self, builder):
        super().__init__()
        self.builder = builder

    def build(self, facts):
        # a copy: the C++ facts object only lives for this call
        facts = SimpleNamespace(**{name: getattr(facts, name) for name in _FACTS})
        result = self.builder.build(facts)
        if isinstance(result, (str, os.PathLike)):
            return str(Path(result).resolve())
        sources, include_dirs, *flags = result
        return str(build(sources, include_dirs, compute_capability=facts.computeCapability,
                         flags=flags[0] if flags else ()))


def create_cuda_force(
    *,
    num_particles: int,
    kernel_library_path: str | os.PathLike[str] | None = None,
    builder=None,
    entrypoint: str = DEFAULT_ENTRYPOINT,
    parameters_file: str | os.PathLike[str] | None = None,
    force_group: int = 0,
    periodic: bool = False,
    uses_box_vectors: bool | None = None,
    outputs_forces: bool = True,
    use_cuda_graphs: bool = True,
    use_openmm_internal_order: bool = False,
):
    """A ``CUDAForce`` running a prebuilt library or the library ``builder`` builds per Context."""

    if (kernel_library_path is None) == (builder is None):
        raise ValueError("give exactly one of kernel_library_path and builder")
    load_cuda_plugin()
    use_box = periodic if uses_box_vectors is None else bool(uses_box_vectors)
    layout = CUDAInputLayoutPositionsBoxVectors if use_box else CUDAInputLayoutPositions
    if builder is None:
        force = CUDAForce(str(Path(kernel_library_path).resolve()), entrypoint, layout, int(num_particles))
    else:
        adapter = _Builder(builder)
        _builders.append(adapter)
        force = CUDAForce(adapter, entrypoint, layout, int(num_particles))
    if parameters_file is not None:
        force.setParametersFile(str(Path(parameters_file).resolve()))
    force.setOutputsForces(outputs_forces)
    force.setUseCudaGraphs(use_cuda_graphs)
    force.setUseOpenMMInternalOrder(use_openmm_internal_order)
    force.setForceGroup(force_group)
    force.setUsesPeriodicBoundaryConditions(periodic)
    return force


_KIND_SHAPES = {0: (), 2: (3,), 3: (3, 3)}   # CUDAKernelOutputKind; per-atom = (numParticles,)


def _cuda_forces(context):
    return [CUDAForce.cast(f) for f in context.getSystem().getForces() if CUDAForce.isinstance(f)]


def observables(context, *names: str) -> dict:
    """``{name: array}`` of the last evaluation, from the Context's CUDAForce outputs tables.

    Shapes follow the output kind: scalar ``()``, per-atom ``(numParticles,)``
    in System order, vector ``(3,)``, 3x3 ``(3, 3)``.  A name must appear in
    exactly one CUDAForce of the System.
    """

    values = {}
    forces = _cuda_forces(context)
    for name in names:
        owners = [f for f in forces if name in f.getOutputNames(context)]
        if len(owners) != 1:
            raise ValueError(f"output {name!r} is provided by {len(owners)} CUDAForces, expected 1")
        force = owners[0]
        kind = force.getOutputKind(context, name)
        values[name] = np.asarray(force.getOutput(context, name)).reshape(
            _KIND_SHAPES.get(kind, (-1,)))
    return values


def drain_capture(context, force, name: str) -> np.ndarray:
    """Rows of output ``name`` captured since the last drain, one row per evaluation."""

    kind = force.getOutputKind(context, name)
    rows = np.asarray(force.drainCapture(context, name))
    return rows.reshape((-1,) + _KIND_SHAPES.get(kind, (context.getSystem().getNumParticles(),)))


__all__ = [
    "CUDADeviceFacts",
    "CUDAForce",
    "CUDAInputLayoutPositions",
    "CUDAInputLayoutPositionsBoxVectors",
    "CUDAKernelAbiVersion",
    "CUDAKernelBuilder",
    "DEFAULT_ENTRYPOINT",
    "assert_minimum_image_box",
    "assert_reduced_form_box",
    "build",
    "create_cuda_force",
    "default_plugin_directory",
    "device_compute_capability",
    "drain_capture",
    "get_include",
    "load_cuda_plugin",
    "observables",
]
