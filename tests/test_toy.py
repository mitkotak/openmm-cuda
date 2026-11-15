"""ABI v4 end to end with the Lennard-Jones toy (examples/lennard_jones) against
OpenMM's own NonbondedForce.  Needs one visible CUDA device (DeviceIndex 0)."""

import sys
from pathlib import Path

import numpy as np
import openmm
import pytest
from openmm import unit

import openmm_cuda

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lennard_jones"))
import model  # noqa: E402

KJ_NM = unit.kilojoule_per_mole / unit.nanometer
RNG = np.random.default_rng(7)


def cube(edge):
    return [openmm.Vec3(edge, 0, 0), openmm.Vec3(0, edge, 0), openmm.Vec3(0, 0, edge)]


def lattice(n_side, spacing, jitter=0.04):
    grid = np.stack(np.meshgrid(*[np.arange(n_side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    return grid * spacing + RNG.uniform(-jitter, jitter, grid.shape) + spacing / 2


def lj_parameters(n, tmp_path):
    sigma = RNG.uniform(0.30, 0.34, n)
    epsilon = RNG.uniform(0.5, 1.0, n)
    return sigma, epsilon, model.write_parameters(tmp_path / "lj.safetensors", sigma, epsilon)


def reference_context(sigma, epsilon, box, cutoff):
    system = openmm.System()
    force = openmm.NonbondedForce()
    for s, e in zip(sigma, epsilon):
        system.addParticle(39.9)
        force.addParticle(0.0, s, e)
    if box is None:
        force.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    else:
        system.setDefaultPeriodicBoxVectors(*cube(box))
        force.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
        force.setCutoffDistance(cutoff)
        force.setUseDispersionCorrection(False)
        force.setReactionFieldDielectric(1.0)
    system.addForce(force)
    return openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))


def toy_context(n, parameters, box, precision="single", **options):
    system = openmm.System()
    for _ in range(n):
        system.addParticle(39.9)
    if box is not None:
        system.setDefaultPeriodicBoxVectors(*cube(box))
    force = model.create_force(n, parameters, periodic=box is not None, **options)
    system.addForce(force)
    context = openmm.Context(system, openmm.VerletIntegrator(0.002),
                             openmm.Platform.getPlatformByName("CUDA"),
                             {"Precision": precision, "DeviceIndex": "0"})
    return context, force


def state(context):
    s = context.getState(getEnergy=True, getForces=True, getPositions=True)
    return (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            s.getForces(asNumpy=True).value_in_unit(KJ_NM),
            s.getPositions(asNumpy=True).value_in_unit(unit.nanometer))


def assert_matches(context, reference):
    energy, forces, positions = state(context)
    reference.setPositions(positions)
    ref_energy, ref_forces, _ = state(reference)
    assert abs(energy - ref_energy) <= 1e-5 * abs(ref_energy) + 1e-4
    assert np.abs(forces - ref_forces).max() <= 2e-5 * np.abs(ref_forces).max()
    # graph path: forces only
    forces_only = context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(KJ_NM)
    assert np.abs(forces_only - ref_forces).max() <= 2e-5 * np.abs(ref_forces).max()
    return positions


def contacts(positions, box, radius):
    delta = positions[None, :, :] - positions[:, None, :]
    if box is not None:
        delta -= box * np.round(delta / box)
    r = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(r, np.inf)
    return (r < radius).sum(1)


@pytest.mark.parametrize("precision", ["single", "mixed"])
def test_periodic_matches_nonbonded_force(tmp_path, precision):
    positions = lattice(8, 0.45)
    box, n = 8 * 0.45, len(positions)
    sigma, epsilon, parameters = lj_parameters(n, tmp_path)
    context, force = toy_context(n, parameters, box, precision)
    reference = reference_context(sigma, epsilon, box, 0.9)
    context.setPositions(positions)
    assert_matches(context, reference)
    context.setVelocitiesToTemperature(300)
    context.getIntegrator().step(300)   # past OpenMM's atom reordering
    current = assert_matches(context, reference)

    outputs = openmm_cuda.observables(context, "atom_energy", "contacts")
    assert outputs["atom_energy"].shape == (n,)
    energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert abs(outputs["atom_energy"].sum() - energy) <= 1e-4 * abs(energy)
    np.testing.assert_array_equal(outputs["contacts"], contacts(current, box, 0.4))
    assert force.getOutputUnits(context, "atom_energy") == "kJ/mol"


def test_nonperiodic_all_pairs(tmp_path):
    positions = lattice(4, 0.42)
    n = len(positions)
    sigma, epsilon, parameters = lj_parameters(n, tmp_path)
    context, _ = toy_context(n, parameters, None, cutoff_nm=0.0)
    context.setPositions(positions)
    assert_matches(context, reference_context(sigma, epsilon, None, None))
    np.testing.assert_array_equal(openmm_cuda.observables(context, "contacts")["contacts"],
                                  contacts(positions, None, 0.4))


def test_capture_and_scratch_regrow(tmp_path):
    dilute = lattice(6, 0.8, 0.0)
    box, n = 6 * 0.8, len(dilute)
    sigma, epsilon, parameters = lj_parameters(n, tmp_path)
    context, force = toy_context(n, parameters, box)
    reference = reference_context(sigma, epsilon, box, 0.9)
    context.setPositions(dilute)
    assert_matches(context, reference)
    before = (list(force.getNeighborCapacities(context)), list(force.getScratchBytes(context)))

    force.startCapture(context, "atom_energy", 16)
    context.getIntegrator().step(5)
    rows = openmm_cuda.drain_capture(context, force, "atom_energy")
    assert rows.shape[1] == n and 5 <= rows.shape[0] <= 6
    np.testing.assert_array_equal(rows[-1], openmm_cuda.observables(context, "atom_energy")["atom_energy"])

    # Denser: the edge list and the scratch that follows it must regrow, and the graph be recaptured.
    dense = dilute * 0.6
    context.setPeriodicBoxVectors(*cube(box * 0.6))
    reference.setPeriodicBoxVectors(*cube(box * 0.6))
    context.setPositions(dense)
    assert_matches(context, reference)
    after = (list(force.getNeighborCapacities(context)), list(force.getScratchBytes(context)))
    assert after[0][0] > before[0][0] and after[1][0] > before[1][0]
    context.getIntegrator().step(3)
    assert len(openmm_cuda.drain_capture(context, force, "atom_energy")) >= 3

    force.startCapture(context, "atom_energy", 2)
    context.getIntegrator().step(5)
    with pytest.raises(Exception, match="dropped"):
        force.drainCapture(context, "atom_energy")
    force.stopCapture(context, "atom_energy")


def test_builder_facts_prebuilt_and_serialization(tmp_path):
    positions = lattice(4, 0.5)
    box, n = 4 * 0.5, len(positions)
    sigma, epsilon, parameters = lj_parameters(n, tmp_path)
    builder = model.Builder(0.9, 0.4)
    system = openmm.System()
    for _ in range(n):
        system.addParticle(1.0)
    system.setDefaultPeriodicBoxVectors(*cube(box))
    force = openmm_cuda.create_cuda_force(builder=builder, entrypoint=model.ENTRYPOINT, num_particles=n,
                                          parameters_file=parameters, periodic=True,
                                          use_openmm_internal_order=True)
    system.addForce(force)
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"),
                             {"DeviceIndex": "0"})
    assert builder.facts.numParticles == n and builder.facts.periodic
    assert builder.facts.computeCapability == openmm_cuda.device_compute_capability(0)
    library = force.getKernelLibraryPathInContext(context)
    with pytest.raises(Exception, match="builder"):
        openmm.XmlSerializer.serialize(system)

    prebuilt = openmm_cuda.create_cuda_force(kernel_library_path=library, entrypoint=model.ENTRYPOINT,
                                             num_particles=n, parameters_file=parameters, periodic=True,
                                             use_openmm_internal_order=True)
    system2 = openmm.System()
    for _ in range(n):
        system2.addParticle(1.0)
    system2.setDefaultPeriodicBoxVectors(*cube(box))
    system2.addForce(prebuilt)
    system2 = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system2))
    context2 = openmm.Context(system2, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"),
                              {"DeviceIndex": "0"})
    context.setPositions(positions)
    context2.setPositions(positions)
    np.testing.assert_array_equal(state(context)[1], state(context2)[1])


def test_bad_parameters_file(tmp_path):
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{not json}      ")
    with pytest.raises(Exception, match="malformed safetensors"):
        toy_context(8, bad, None, cutoff_nm=0.0)


def test_latch_raises(tmp_path):
    positions = lattice(2, 0.5)
    positions[1] = positions[0]   # overlapping atoms: infinite LJ energy
    n = len(positions)
    _, _, parameters = lj_parameters(n, tmp_path)
    context, force = toy_context(n, parameters, None, cutoff_nm=0.0)
    context.setPositions(positions)
    with pytest.raises(Exception, match="latched a failure: lennard_jones: non-finite"):
        context.getState(getForces=True)
        force.drainLatches(context)


def test_box_helpers():
    openmm_cuda.assert_minimum_image_box(np.diag([3.0, 3.0, 3.0]), 1.2)
    with pytest.raises(ValueError, match="twice the cutoff"):
        openmm_cuda.assert_minimum_image_box(np.diag([3.0, 3.0, 2.0]), 1.2)
    with pytest.raises(ValueError, match="reduced form"):
        openmm_cuda.assert_reduced_form_box([[3, 0, 0], [2, 3, 0], [0, 0, 3]])
    # rhombic dodecahedron (reduced form): perpendicular width below the edge
    d = 4.0
    rhombic = [[d, 0, 0], [0, d, 0], [d / 2, d / 2, d * np.sqrt(2) / 2]]
    openmm_cuda.assert_minimum_image_box(rhombic, 1.4)
