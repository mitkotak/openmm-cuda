"""User-facing CUDA kernel descriptors for OpenMM-CUDA."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path


DEFAULT_ENTRYPOINT = "openmm_cuda_evaluate"

#: Size of the buffer handed to ``<entrypoint>_drain_latches``; the runtime's
#: own messages are formatted into 768-byte buffers.
_DRAIN_MESSAGE_BYTES = 1024


class KernelLatchError(RuntimeError):
    """A generated kernel's sticky failure latch was set during the run."""


def drain_kernel_latches(
    library_path: str | Path, *, entrypoint: str = DEFAULT_ENTRYPOINT
) -> None:
    """Read the kernel's sticky failure latches at the END of a run.

    coverage_honesty_20260924 item 5.  The generated pipeline latches a
    neighbour-storage overflow, a broken box invariant and a non-finite /
    saturating force in pinned memory, and its OpenMM preparation hook raises
    on them -- but that hook runs at the START of a step, so the latches of a
    run's LAST step (in practice its last few, since OpenMM's ``step(n)`` is
    asynchronous and the device runs behind the host poll) are never read.  A
    benchmark whose final step overflowed therefore printed a timing and
    exited 0, on a step whose forces had been discarded.

    Call this after the timed loop, before reporting anything.  It
    synchronizes the device and runs exactly the checks the preparation hook
    runs, raising ``KernelLatchError`` when any latch is set.  It is host-only
    and adds nothing to any per-step path.

    A library built before this entry point existed simply has no such symbol;
    that is reported as ``KernelLatchError`` too, because silently skipping the
    check would reintroduce the hole this exists to close.
    """

    path = Path(library_path).resolve()
    library = ctypes.CDLL(str(path))
    symbol = f"{entrypoint}_drain_latches"
    try:
        drain = getattr(library, symbol)
    except AttributeError as error:
        raise KernelLatchError(
            f"{path} exports no {symbol}; it was generated before the "
            f"end-of-run latch drain existed, so a failure on the run's last "
            f"step cannot be ruled out"
        ) from error
    drain.argtypes = (ctypes.c_char_p, ctypes.c_int32)
    drain.restype = ctypes.c_int
    message = ctypes.create_string_buffer(_DRAIN_MESSAGE_BYTES)
    status = drain(message, _DRAIN_MESSAGE_BYTES)
    if status == 0:
        return
    detail = message.value.decode("utf-8", "replace").strip()
    raise KernelLatchError(
        f"{symbol} returned {status}"
        + (f": {detail}" if detail else " with no message")
    )


@dataclass(frozen=True)
class CUDAKernelLibrary:
    """A compiled library exposing the OpenMM-CUDA force ABI."""

    path: Path
    entrypoint: str = DEFAULT_ENTRYPOINT
    uses_box_vectors: bool = False

    def drain_latches(self) -> None:
        """See ``drain_kernel_latches``: the end-of-run failure-latch read."""

        drain_kernel_latches(self.path, entrypoint=self.entrypoint)

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        entrypoint: str = DEFAULT_ENTRYPOINT,
        uses_box_vectors: bool = False,
    ) -> CUDAKernelLibrary:
        return cls(Path(path).resolve(), entrypoint, bool(uses_box_vectors))

    def create_force(
        self,
        *,
        num_particles: int,
        force_group: int = 0,
        periodic: bool | None = None,
        uses_box_vectors: bool | None = None,
        outputs_forces: bool = True,
        use_cuda_graphs: bool = True,
        use_openmm_internal_order: bool = False,
    ):
        import openmm_cuda

        use_box = self.uses_box_vectors if uses_box_vectors is None else bool(uses_box_vectors)
        force_periodic = use_box if periodic is None else bool(periodic)
        layout = (
            openmm_cuda.CUDAInputLayoutPositionsBoxVectors
            if use_box
            else openmm_cuda.CUDAInputLayoutPositions
        )
        force = openmm_cuda.CUDAForce(
            str(self.path),
            self.entrypoint,
            layout,
            int(num_particles),
        )
        force.setOutputsForces(outputs_forces)
        force.setUseCudaGraphs(use_cuda_graphs)
        force.setUseOpenMMInternalOrder(use_openmm_internal_order)
        force.setForceGroup(force_group)
        force.setUsesPeriodicBoundaryConditions(force_periodic)
        return force
