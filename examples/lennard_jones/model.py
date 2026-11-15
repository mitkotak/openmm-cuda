"""The Lennard-Jones toy as a model package would ship it: parameters in
safetensors, and a builder compiling ``lennard_jones.cu`` for the Context."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

import openmm_cuda

SOURCE = Path(__file__).resolve().parent / "lennard_jones.cu"
ENTRYPOINT = "lennard_jones"


def write_parameters(path, sigma_nm, epsilon_kj_mol) -> Path:
    save_file({"sigma": np.asarray(sigma_nm, np.float32),
               "epsilon": np.asarray(epsilon_kj_mol, np.float32)}, str(path))
    return Path(path)


class Builder:
    """The builder contract: ``build(facts)`` returns (sources, include_dirs[, flags]) or a path."""

    def __init__(self, cutoff_nm: float, contact_nm: float):
        self.flags = (f"-DLJ_CUTOFF_NM={cutoff_nm!r}", f"-DCONTACT_NM={contact_nm!r}")
        self.facts = None

    def build(self, facts):
        self.facts = facts
        return [SOURCE], [], self.flags


def create_force(num_particles, parameters, *, cutoff_nm=0.9, contact_nm=0.4, periodic=True, **options):
    return openmm_cuda.create_cuda_force(
        builder=Builder(cutoff_nm, contact_nm), entrypoint=ENTRYPOINT, num_particles=num_particles,
        parameters_file=parameters, periodic=periodic, use_openmm_internal_order=True, **options)
