"""Build and install the OpenMM-CUDAForce plugin into the active environment."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"


def _openmm_dir() -> Path:
    import openmm

    return Path(openmm.version.openmm_library_path).resolve().parent


def build_plugin(
    *,
    openmm_dir: str | os.PathLike[str] | None = None,
    cuda_home: str | os.PathLike[str] | None = None,
    build_dir: str | os.PathLike[str] = BUILD_DIR,
) -> Path:
    build_path = Path(build_dir).resolve()
    resolved_openmm_dir = Path(openmm_dir).resolve() if openmm_dir else _openmm_dir()
    cmake = "/usr/bin/cmake" if Path("/usr/bin/cmake").is_file() else shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("cmake is required to build OpenMM-CUDAForce")
    swig = shutil.which("swig")
    if swig is None:
        raise RuntimeError("swig is required; install it with `uv add swig`")

    configure = [
        cmake,
        "-S",
        str(ROOT),
        "-B",
        str(build_path),
        f"-DOPENMM_DIR={resolved_openmm_dir}",
        f"-DPYTHON_EXECUTABLE={sys.executable}",
        f"-DSWIG_EXECUTABLE={swig}",
        "-DOPENMM_CUDA_BUILD_PYTHON_WRAPPERS=ON",
    ]
    if cuda_home is not None:
        configure.append(f"-DCUDA_TOOLKIT_ROOT_DIR={Path(cuda_home).resolve()}")
    subprocess.run(configure, check=True)
    # PythonInstall depends on OpenMMCUDAForce + OpenMMCUDAForceCUDA and pip-installs.
    subprocess.run(
        [cmake, "--build", str(build_path), "--target", "PythonInstall"],
        check=True,
    )
    return build_path


def main() -> None:
    build_plugin()


if __name__ == "__main__":
    main()
