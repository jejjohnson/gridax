"""Ghost-ring zeroing utilities for Arakawa C-grid operators."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pipekit_array.arrays import namespace_of, pad, set_at


if TYPE_CHECKING:
    from jaxtyping import Array
else:
    Array = np.ndarray


def interior(values: Array, like: Array, ghost: int = 1) -> Array:
    """Create an array shaped like ``like``, zero everywhere except the interior.

    Only the axes that lost a ghost ring are padded: an axis where
    ``like`` is ``2 * ghost`` longer than ``values`` gets ``ghost`` zeros on
    each side, and an axis of equal length (a leading batch axis such as
    time, ensemble member or layer) is kept whole. So a 2-D stencil on
    ``[*batch, Ny, Nx]`` pads back to ``[*batch, Ny, Nx]``, and a 3-D one
    on ``[Nz, Ny, Nx]`` still pads its z ghost slabs.

    Args:
        values: Interior values to embed, ``[*batch, Ny - 2*ghost, Nx - 2*ghost]``.
        like: Reference array whose shape defines the output.
        ghost: Width of the ghost ring (default 1).

    Returns:
        Zero-padded array with ``values`` written to the interior.

    Raises:
        ValueError: If ``values`` and ``like`` differ in rank, or an axis differs by
            anything other than ``0`` or ``2 * ghost``.

    Examples:
        >>> import gridax.stencils, numpy as np
        >>> values = np.array([[1.0]])  # one interior point of a [3, 3] field
        >>> gridax.stencils.interior(values, np.zeros((3, 3))).tolist()
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        >>> batch = np.ones((2, 1, 1))  # two members, the leading axis is kept
        >>> gridax.stencils.interior(batch, np.zeros((2, 3, 3))).shape
        (2, 3, 3)
        >>> gridax.stencils.interior(values, np.zeros((5, 5)), ghost=2).tolist()[2]
        [0.0, 0.0, 1.0, 0.0, 0.0]
    """
    if values.ndim != like.ndim:
        raise ValueError(
            f"interior: values has rank {values.ndim}, like has rank {like.ndim}"
        )
    slices = []
    for n_like, n_val in zip(like.shape, values.shape, strict=True):
        if n_like - n_val == 2 * ghost:
            slices.append(slice(ghost, -ghost))
        elif n_like == n_val:
            slices.append(slice(None))
        else:
            raise ValueError(
                f"interior: values {values.shape} does not fit like {like.shape} "
                f"with ghost={ghost} (each axis must match or be 2*ghost shorter)"
            )
    xp = namespace_of(values, like)
    out = xp.zeros(like.shape, dtype=xp.result_type(like, values))
    return set_at(out, tuple(slices), values)


def zero_z_ghosts(arr: Array) -> Array:
    """Zero the first and last slices along axis 0.

    Args:
        arr: 3-D (or higher) array whose first and last z-slices should be zeroed.

    Returns:
        Array with ``arr[0]`` and ``arr[-1]`` set to zero.
    """
    # Same values as ``arr.at[0].set(0.0).at[-1].set(0.0)``, written as a
    # pad of the interior slabs: the two scatters into the full array become
    # one fusible pad, and XLA can skip computing the discarded ghost slabs
    # of ``arr`` (``coriolis`` in 3-D: forward ~1.6x faster on CPU).
    if arr.shape[0] <= 2:
        return namespace_of(arr).zeros_like(arr)
    return pad(arr[1:-1], ((1, 1),) + ((0, 0),) * (arr.ndim - 1))
