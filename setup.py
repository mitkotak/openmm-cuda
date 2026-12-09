"""Build and bundle the ABI v4 wrapper and native plugin libraries."""
from pathlib import Path
import shutil
import subprocess

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent


class BuildPlugin(build_ext):
    def run(self):
        import openmm

        openmm_dir = Path(openmm.version.openmm_library_path).resolve().parent
        cmake = "/usr/bin/cmake" if Path("/usr/bin/cmake").is_file() else "cmake"
        native = Path(self.build_temp).resolve() / "native"
        subprocess.run([
            cmake, "-S", str(ROOT), "-B", str(native),
            f"-DOPENMM_DIR={openmm_dir}",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
        ], check=True)
        subprocess.run([cmake, "--build", str(native), "--parallel", "2"], check=True)
        wrapper = native / "CUDAForcePluginWrapper.cpp"
        subprocess.run([
            "swig", "-python", "-c++", "-o", str(wrapper),
            f"-I{ROOT / 'openmmapi/include'}", f"-I{openmm_dir / 'include'}",
            str(ROOT / "python/openmm_cuda.i"),
        ], check=True)
        extension = self.extensions[0]
        extension.sources = [str(wrapper)]
        extension.include_dirs = [str(ROOT / "openmmapi/include"), str(openmm_dir / "include")]
        extension.library_dirs = [str(native), str(openmm_dir / "lib")]
        super().run()
        package = Path(self.get_ext_fullpath(extension.name)).resolve().parent
        shutil.copy2(native / "openmm_cuda.py", package / "_wrapper.py")
        shutil.copytree(ROOT / "openmmapi/include", package / "include", dirs_exist_ok=True)
        libraries = package / "lib"
        libraries.mkdir(exist_ok=True)
        shutil.copy2(native / "libOpenMMCUDAForce.so", libraries)
        for name in ("libOpenMMCUDAForceCUDA.so", "libOpenMMCUDAForceHIP.so"):   # whichever were built
            if (native / name).is_file():
                shutil.copy2(native / name, libraries)


setup(
    packages=["openmm_cuda"],
    ext_modules=[Extension(
        "openmm_cuda._openmm_cuda", sources=[],
        libraries=["OpenMM", "OpenMMCUDAForce"],
        extra_compile_args=["-std=c++17"],
        runtime_library_dirs=["$ORIGIN/lib", "$ORIGIN/../OpenMM.libs/lib"],
    )],
    cmdclass={"build_ext": BuildPlugin},
    zip_safe=False,
)
