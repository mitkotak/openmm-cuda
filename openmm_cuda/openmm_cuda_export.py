"""Small Python helpers for OpenMM-CUDA artifacts."""

from __future__ import annotations

import os
from pathlib import Path

from .kernel import CUDAKernelLibrary, DEFAULT_ENTRYPOINT


def create_cuda_force(
    *,
    kernel_library_path: str | os.PathLike[str],
    num_particles: int,
    entrypoint: str = DEFAULT_ENTRYPOINT,
    force_group: int = 0,
    periodic: bool = False,
    uses_box_vectors: bool | None = None,
    outputs_forces: bool = True,
    use_cuda_graphs: bool = True,
    use_openmm_internal_order: bool = False,
):
    use_box = periodic if uses_box_vectors is None else bool(uses_box_vectors)
    return CUDAKernelLibrary.from_path(
        Path(kernel_library_path).resolve(),
        entrypoint=entrypoint,
        uses_box_vectors=use_box,
    ).create_force(
        num_particles=num_particles,
        force_group=force_group,
        periodic=periodic,
        uses_box_vectors=use_box,
        outputs_forces=outputs_forces,
        use_cuda_graphs=use_cuda_graphs,
        use_openmm_internal_order=use_openmm_internal_order,
    )
