"""Register a compiled potential with OpenMM-ML (``MLPotential(name)``)."""

from __future__ import annotations


def register_ml_potential(name: str, add_forces) -> None:
    """``MLPotential(name, **defaults).createSystem(...)`` calls
    ``add_forces(topology, system, atoms, forceGroup, **{**defaults, **args})``,
    which adds the model's forces (typically ``openmm_cuda.create_cuda_force``)."""

    from openmmml.mlpotential import MLPotential, MLPotentialImpl, MLPotentialImplFactory

    class Impl(MLPotentialImpl):
        def __init__(self, defaults):
            self.defaults = defaults

        def addForces(self, topology, system, atoms, forceGroup, **args):
            add_forces(topology, system, atoms, forceGroup, **{**self.defaults, **args})

    class Factory(MLPotentialImplFactory):
        def createImpl(self, name, **args):
            return Impl(args)

    MLPotential.registerImplFactory(name, Factory())
