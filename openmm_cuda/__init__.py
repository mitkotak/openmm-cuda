"""Force-only CUDA kernels for OpenMM.

The public primitive mirrors OpenMM-JAX/OpenMM-Torch usage: construct a
``CUDAForce`` from a compiled CUDA shared library and add it to an OpenMM
``System``.  Model packages own code generation; this package owns the OpenMM
plugin boundary and CUDA buffer ABI.
"""

from __future__ import annotations

from pathlib import Path
from openmm import Platform as _Platform
from . import _wrapper

CUDAForce = _wrapper.CUDAForce
CUDAInputLayoutPositions = _wrapper.CUDAInputLayoutPositions
CUDAInputLayoutPositionsBoxVectors = _wrapper.CUDAInputLayoutPositionsBoxVectors
CUDAKernelAbiVersion = _wrapper.CUDAKernelAbiVersion
_DEFAULT_PLUGIN_DIR = Path(__file__).resolve().parent / "lib"
_loaded_plugin_dirs: set[Path] = set()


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
    """Headers for compiling an independent ABI v3 kernel library."""
    return Path(__file__).resolve().parent / "include"


def create_cuda_force(*args, **kwargs):
    load_cuda_plugin()
    from .openmm_cuda_export import create_cuda_force as _create_cuda_force

    return _create_cuda_force(*args, **kwargs)


def drain_kernel_latches(*args, **kwargs):
    """Synchronize and read the generated library's sticky failure latches."""

    from .kernel import drain_kernel_latches as _drain

    return _drain(*args, **kwargs)


__all__ = [
    "CUDAForce",
    "CUDAInputLayoutPositions",
    "CUDAInputLayoutPositionsBoxVectors",
    "CUDAKernelAbiVersion",
    "create_cuda_force",
    "get_include",
    "default_plugin_directory",
    "drain_kernel_latches",
    "load_cuda_plugin",
]
