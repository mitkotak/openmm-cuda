"""Compile a kernel library with nvcc, cached by content (pytools.persistent_dict)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from pytools.persistent_dict import NoSuchEntryError, WriteOncePersistentDict

_HEADER_SUFFIXES = {".h", ".hpp", ".cuh", ".inc"}
_cache: WriteOncePersistentDict | None = None


def _library_cache() -> WriteOncePersistentDict:
    global _cache
    if _cache is None:
        _cache = WriteOncePersistentDict("openmm_cuda-build-v1", safe_sync=False)
    return _cache


def _nvcc(nvcc: str | None) -> str:
    found = nvcc or os.environ.get("OPENMM_CUDA_NVCC") or shutil.which("nvcc")
    if not found:
        raise FileNotFoundError("nvcc not found: pass nvcc= or set OPENMM_CUDA_NVCC")
    return found


def device_compute_capability(device_index: int = 0) -> int:
    """``major * 10 + minor`` of a process-visible CUDA device (driver API)."""

    cuda = ctypes.CDLL("libcuda.so.1")
    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), int(device_index)):
        raise RuntimeError(f"CUDA device {device_index} is not available")
    cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device)   # COMPUTE_CAPABILITY_MAJOR
    cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, device)   # COMPUTE_CAPABILITY_MINOR
    return 10 * major.value + minor.value


def build(sources, include_dirs=(), *, compute_capability: int | None = None,
          flags=(), nvcc: str | None = None) -> Path:
    """Compile ``sources`` (paths) into a shared library and return its path.

    ``openmm_cuda.get_include()`` is always on the include path.  The cache
    key covers the sources, every header under ``include_dirs``, the flags,
    the target architecture and the nvcc version, so an edit anywhere rebuilds.
    """

    from . import get_include

    sources = [Path(s).resolve() for s in sources]
    include_dirs = [Path(d).resolve() for d in include_dirs] + [get_include()]
    if compute_capability is None:
        compute_capability = device_compute_capability()
    compiler = _nvcc(nvcc)
    version = subprocess.run([compiler, "--version"], check=True, capture_output=True, text=True).stdout
    command = [compiler, "-shared", "-Xcompiler", "-fPIC", "-std=c++17", "-O3",
               f"-arch=sm_{int(compute_capability)}", *map(str, flags)]
    command += [f"-I{d}" for d in include_dirs]

    digest = hashlib.sha256()
    for part in (version, *command):
        digest.update(part.encode() + b"\0")
    for source in sources:
        digest.update(source.read_bytes() + b"\0")
    for directory in include_dirs:
        for header in sorted(p for p in directory.rglob("*") if p.suffix in _HEADER_SUFFIXES):
            digest.update(str(header.relative_to(directory)).encode() + b"\0" + header.read_bytes())
    key = digest.hexdigest()

    cache = _library_cache()
    library = Path(cache.container_dir) / f"{key}.so"
    try:
        binary = cache.fetch(key)
    except NoSuchEntryError:
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "library.so"
            subprocess.run([*command, *map(str, sources), "-o", str(output)], check=True)
            binary = output.read_bytes()
        cache.store_if_not_present(key, binary)
    if not library.exists():
        partial = library.with_suffix(f".{os.getpid()}.part")
        partial.write_bytes(binary)
        partial.replace(library)
    return library
