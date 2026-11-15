"""Host checks of a periodic box against what ``OpenMMConventions.cuh`` assumes.

Rows are the box vectors (OpenMM's layout), in any one length unit shared with
the cutoff.  ``applyPeriodicToDelta`` (OpenMM's ``APPLY_PERIODIC_TO_DELTA``) is
a minimum image for a box in reduced form whose perpendicular widths are all
at least twice the cutoff.
"""

from __future__ import annotations

import numpy as np

#: Relative size of an off-diagonal entry that counts as zero (lengths/angles round-off).
ZERO_TOLERANCE = 1e-8


def _box(vectors) -> np.ndarray:
    box = np.asarray(vectors, dtype=np.float64)
    if box.shape != (3, 3):
        raise ValueError(f"expected three box vectors, got shape {box.shape}")
    return box


def assert_reduced_form_box(vectors) -> None:
    """Refuse a box outside OpenMM's reduced form (``ContextImpl::setPeriodicBoxVectors``' rules)."""

    a, b, c = _box(vectors)
    if not (a[0] > 0 and b[1] > 0 and c[2] > 0):
        raise ValueError(f"box diagonal must be positive: {[a[0], b[1], c[2]]}")
    if abs(a[1]) > ZERO_TOLERANCE * a[0] or abs(a[2]) > ZERO_TOLERANCE * a[0] \
            or abs(b[2]) > ZERO_TOLERANCE * b[1]:
        raise ValueError("box not in reduced form: a must lie along x and b in the x-y plane")
    slack = 1 + ZERO_TOLERANCE
    if a[0] * slack < 2 * abs(b[0]) or a[0] * slack < 2 * abs(c[0]) or b[1] * slack < 2 * abs(c[1]):
        raise ValueError("box not in reduced form: need a_x >= 2|b_x|, a_x >= 2|c_x|, b_y >= 2|c_y|")


def perpendicular_widths(vectors) -> np.ndarray:
    """Distance between each pair of opposite faces."""

    box = _box(vectors)
    volume = abs(float(np.linalg.det(box)))
    if volume == 0.0:
        raise ValueError("box vectors are degenerate")
    return np.array([volume / np.linalg.norm(np.cross(box[(i + 1) % 3], box[(i + 2) % 3]))
                     for i in range(3)])


def assert_minimum_image_box(vectors, cutoff: float) -> None:
    """Refuse a box whose minimum image is ambiguous at ``cutoff`` (any width < 2 cutoff)."""

    assert_reduced_form_box(vectors)
    widths = perpendicular_widths(vectors)
    if float(widths.min()) < 2.0 * float(cutoff):
        raise ValueError(f"box widths {widths.tolist()} are below twice the cutoff {cutoff}")
