"""Raw finite-difference and averaging stencils for Arakawa C-grids.

One rule names and shapes every function here. ``<op>_<axis>_<side>_<d>d``
reads the trailing ``d`` axes of a ``[*batch, *spatial]`` array (any leading
axes are batch axes: time, ensemble member, layer), returns the interior of
all ``d`` spatial axes (each one cell shorter at both ends), and shifts by
one cell along ``<axis>``:

- ``<op>``: ``diff`` (``h[+] - h[-]``) or ``avg`` (``(h[+] + h[-]) / 2``);
- ``<axis>``: ``x`` (last axis), ``y`` (second to last) or ``z`` (third);
- ``<side>``: ``fwd`` (the destination is half a cell ahead of the source,
  e.g. T → U) or ``bwd`` (half a cell behind, e.g. U → T);
- ``<d>``: the spatial rank, 1, 2 or 3.

The four-point corner averages ``avg_x<side>_y<side>_<d>d`` shift in both x
and y. No function applies a metric (no division by Δx or
R cos φ Δλ) or pads the result: the caller scales it and pads it back
with :func:`interior`. They are plain slicing and arithmetic, so they run on
any array backend (NumPy, JAX, CuPy, ...); on JAX they are compatible with
``jax.jit``, ``jax.vmap`` and ``jax.grad``.

Examples:
    >>> import gridax.stencils, numpy as np
    >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
    >>> raw = gridax.stencils.diff_x_fwd_2d(
    ...     h
    ... )  # pure index arithmetic, [Ny-2, Nx-2]
    >>> raw.shape
    (2, 3)
    >>> scaled = raw / 2.0  # the caller applies the metric, here dx = 2
    >>> result = gridax.stencils.interior(scaled, h)  # pad back to [Ny, Nx]
    >>> result.shape, float(result[1, 1])
    ((4, 5), 0.5)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from jaxtyping import Float
from pipekit_array.arrays import optimization_barrier


if TYPE_CHECKING:
    from jaxtyping import Array
else:
    Array = np.ndarray


def diff_x_fwd_1d(h: Float[Array, "*batch Nx"]) -> Float[Array, "*batch Nx-2"]:
    """Forward difference in x, 1-D: T (or V) → U (or X) points.

    Δx h[i+½] = h[i+1] − h[i]

    Args:
        h: Field with its ghost ring on the trailing 1 axis; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 1 spatial axis; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(5.0)  # h[i] = i
        >>> gridax.diff_x_fwd_1d(h).tolist()
        [1.0, 1.0, 1.0]
    """
    return h[..., 2:] - h[..., 1:-1]


def diff_x_bwd_1d(h: Float[Array, "*batch Nx"]) -> Float[Array, "*batch Nx-2"]:
    """Backward difference in x, 1-D: U (or X) → T (or V) points.

    Δx h[i] = h[i+½] − h[i−½]

    Args:
        h: Field with its ghost ring on the trailing 1 axis; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 1 spatial axis; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(5.0)  # h[i] = i
        >>> gridax.diff_x_bwd_1d(h).tolist()
        [1.0, 1.0, 1.0]
    """
    return h[..., 1:-1] - h[..., :-2]


def avg_x_fwd_1d(h: Float[Array, "*batch Nx"]) -> Float[Array, "*batch Nx-2"]:
    """Forward average in x, 1-D: T (or V) → U (or X) points.

    h̄[i+½] = ½ (h[i] + h[i+1])

    Args:
        h: Field with its ghost ring on the trailing 1 axis; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 1 spatial axis; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(5.0)  # h[i] = i
        >>> gridax.avg_x_fwd_1d(h).tolist()
        [1.5, 2.5, 3.5]
    """
    return 0.5 * (h[..., 1:-1] + h[..., 2:])


def avg_x_bwd_1d(h: Float[Array, "*batch Nx"]) -> Float[Array, "*batch Nx-2"]:
    """Backward average in x, 1-D: U (or X) → T (or V) points.

    h̄[i] = ½ (h[i+½] + h[i−½])

    Args:
        h: Field with its ghost ring on the trailing 1 axis; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 1 spatial axis; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(5.0)  # h[i] = i
        >>> gridax.avg_x_bwd_1d(h).tolist()
        [0.5, 1.5, 2.5]
    """
    return 0.5 * (h[..., 1:-1] + h[..., :-2])


def diff_x_fwd_2d(h: Float[Array, "*batch Ny Nx"]) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Forward difference in x, 2-D: T (or V) → U (or X) points.

    Δx h[j, i+½] = h[j, i+1] − h[j, i]

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 2 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.diff_x_fwd_2d(h).tolist()
        [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    """
    return h[..., 1:-1, 2:] - h[..., 1:-1, 1:-1]


def diff_x_bwd_2d(h: Float[Array, "*batch Ny Nx"]) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Backward difference in x, 2-D: U (or X) → T (or V) points.

    Δx h[j, i] = h[j, i+½] − h[j, i−½]

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 2 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.diff_x_bwd_2d(h).tolist()
        [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    """
    return h[..., 1:-1, 1:-1] - h[..., 1:-1, :-2]


def diff_y_fwd_2d(h: Float[Array, "*batch Ny Nx"]) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Forward difference in y, 2-D: T (or U) → V (or X) points.

    Δy h[j+½, i] = h[j+1, i] − h[j, i]

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 2 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.diff_y_fwd_2d(h).tolist()
        [[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]
    """
    return h[..., 2:, 1:-1] - h[..., 1:-1, 1:-1]


def diff_y_bwd_2d(h: Float[Array, "*batch Ny Nx"]) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Backward difference in y, 2-D: V (or X) → T (or U) points.

    Δy h[j, i] = h[j+½, i] − h[j−½, i]

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 2 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.diff_y_bwd_2d(h).tolist()
        [[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]
    """
    return h[..., 1:-1, 1:-1] - h[..., :-2, 1:-1]


def avg_x_fwd_2d(h: Float[Array, "*batch Ny Nx"]) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Forward average in x, 2-D: T (or V) → U (or X) points.

    h̄[j, i+½] = ½ (h[j, i] + h[j, i+1])

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 2 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.avg_x_fwd_2d(h).tolist()
        [[6.5, 7.5, 8.5], [11.5, 12.5, 13.5]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1] + h[..., 1:-1, 2:])


def avg_x_bwd_2d(h: Float[Array, "*batch Ny Nx"]) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Backward average in x, 2-D: U (or X) → T (or V) points.

    h̄[j, i] = ½ (h[j, i+½] + h[j, i−½])

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 2 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.avg_x_bwd_2d(h).tolist()
        [[5.5, 6.5, 7.5], [10.5, 11.5, 12.5]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1] + h[..., 1:-1, :-2])


def avg_y_fwd_2d(h: Float[Array, "*batch Ny Nx"]) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Forward average in y, 2-D: T (or U) → V (or X) points.

    h̄[j+½, i] = ½ (h[j, i] + h[j+1, i])

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 2 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.avg_y_fwd_2d(h).tolist()
        [[8.5, 9.5, 10.5], [13.5, 14.5, 15.5]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1] + h[..., 2:, 1:-1])


def avg_y_bwd_2d(h: Float[Array, "*batch Ny Nx"]) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Backward average in y, 2-D: V (or X) → T (or U) points.

    h̄[j, i] = ½ (h[j+½, i] + h[j−½, i])

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 2 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.avg_y_bwd_2d(h).tolist()
        [[3.5, 4.5, 5.5], [8.5, 9.5, 10.5]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1] + h[..., :-2, 1:-1])


def diff_x_fwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Forward difference in x, 3-D: T (or V) → U (or X) points.

    Δx h[k, j, i+½] = h[k, j, i+1] − h[k, j, i]

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.diff_x_fwd_3d(h).tolist()
        [[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]]
    """
    return h[..., 1:-1, 1:-1, 2:] - h[..., 1:-1, 1:-1, 1:-1]


def diff_x_bwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Backward difference in x, 3-D: U (or X) → T (or V) points.

    Δx h[k, j, i] = h[k, j, i+½] − h[k, j, i−½]

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.diff_x_bwd_3d(h).tolist()
        [[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]]
    """
    return h[..., 1:-1, 1:-1, 1:-1] - h[..., 1:-1, 1:-1, :-2]


def diff_y_fwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Forward difference in y, 3-D: T (or U) → V (or X) points.

    Δy h[k, j+½, i] = h[k, j+1, i] − h[k, j, i]

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.diff_y_fwd_3d(h).tolist()
        [[[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]]
    """
    return h[..., 1:-1, 2:, 1:-1] - h[..., 1:-1, 1:-1, 1:-1]


def diff_y_bwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Backward difference in y, 3-D: V (or X) → T (or U) points.

    Δy h[k, j, i] = h[k, j+½, i] − h[k, j−½, i]

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.diff_y_bwd_3d(h).tolist()
        [[[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]]
    """
    return h[..., 1:-1, 1:-1, 1:-1] - h[..., 1:-1, :-2, 1:-1]


def diff_z_fwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Forward difference in z, 3-D: T → W points.

    Δz h[k+½, j, i] = h[k+1, j, i] − h[k, j, i]

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.diff_z_fwd_3d(h).tolist()
        [[[20.0, 20.0, 20.0], [20.0, 20.0, 20.0]]]
    """
    return h[..., 2:, 1:-1, 1:-1] - h[..., 1:-1, 1:-1, 1:-1]


def diff_z_bwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Backward difference in z, 3-D: W → T points.

    Δz h[k, j, i] = h[k+½, j, i] − h[k−½, j, i]

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw difference on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.diff_z_bwd_3d(h).tolist()
        [[[20.0, 20.0, 20.0], [20.0, 20.0, 20.0]]]
    """
    return h[..., 1:-1, 1:-1, 1:-1] - h[..., :-2, 1:-1, 1:-1]


def avg_x_fwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Forward average in x, 3-D: T (or V) → U (or X) points.

    h̄[k, j, i+½] = ½ (h[k, j, i] + h[k, j, i+1])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_x_fwd_3d(h).tolist()
        [[[26.5, 27.5, 28.5], [31.5, 32.5, 33.5]]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1, 1:-1] + h[..., 1:-1, 1:-1, 2:])


def avg_x_bwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Backward average in x, 3-D: U (or X) → T (or V) points.

    h̄[k, j, i] = ½ (h[k, j, i+½] + h[k, j, i−½])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_x_bwd_3d(h).tolist()
        [[[25.5, 26.5, 27.5], [30.5, 31.5, 32.5]]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1, 1:-1] + h[..., 1:-1, 1:-1, :-2])


def avg_y_fwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Forward average in y, 3-D: T (or U) → V (or X) points.

    h̄[k, j+½, i] = ½ (h[k, j, i] + h[k, j+1, i])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_y_fwd_3d(h).tolist()
        [[[28.5, 29.5, 30.5], [33.5, 34.5, 35.5]]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1, 1:-1] + h[..., 1:-1, 2:, 1:-1])


def avg_y_bwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Backward average in y, 3-D: V (or X) → T (or U) points.

    h̄[k, j, i] = ½ (h[k, j+½, i] + h[k, j−½, i])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_y_bwd_3d(h).tolist()
        [[[23.5, 24.5, 25.5], [28.5, 29.5, 30.5]]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1, 1:-1] + h[..., 1:-1, :-2, 1:-1])


def avg_z_fwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Forward average in z, 3-D: T → W points.

    h̄[k+½, j, i] = ½ (h[k, j, i] + h[k+1, j, i])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_z_fwd_3d(h).tolist()
        [[[36.0, 37.0, 38.0], [41.0, 42.0, 43.0]]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1, 1:-1] + h[..., 2:, 1:-1, 1:-1])


def avg_z_bwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Backward average in z, 3-D: W → T points.

    h̄[k, j, i] = ½ (h[k+½, j, i] + h[k−½, j, i])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes; no metric applied.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_z_bwd_3d(h).tolist()
        [[[16.0, 17.0, 18.0], [21.0, 22.0, 23.0]]]
    """
    return 0.5 * (h[..., 1:-1, 1:-1, 1:-1] + h[..., :-2, 1:-1, 1:-1])


def avg_xfwd_yfwd_2d(
    h: Float[Array, "*batch Ny Nx"],
) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Four-point average, fwd in x and fwd in y, 2-D: T → X points.

    h̄[j+½, i+½] = ¼ (h[j, i] + h[j, i+1] + h[j+1, i] + h[j+1, i+1])

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 2 spatial axes.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.avg_xfwd_yfwd_2d(h).tolist()
        [[9.0, 10.0, 11.0], [14.0, 15.0, 16.0]]
    """
    return 0.25 * (
        h[..., 1:-1, 1:-1] + h[..., 1:-1, 2:] + h[..., 2:, 1:-1] + h[..., 2:, 2:]
    )


def avg_xbwd_ybwd_2d(
    h: Float[Array, "*batch Ny Nx"],
) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Four-point average, bwd in x and bwd in y, 2-D: X → T points.

    h̄[j, i] = ¼ (h[j+½, i+½] + h[j−½, i+½] + h[j+½, i−½] + h[j−½, i−½])

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 2 spatial axes.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.avg_xbwd_ybwd_2d(h).tolist()
        [[3.0, 4.0, 5.0], [8.0, 9.0, 10.0]]
    """
    return 0.25 * (
        h[..., 1:-1, 1:-1] + h[..., :-2, 1:-1] + h[..., 1:-1, :-2] + h[..., :-2, :-2]
    )


def avg_xbwd_yfwd_2d(
    h: Float[Array, "*batch Ny Nx"],
) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Four-point average, bwd in x and fwd in y, 2-D: U → V points.

    h̄[j+½, i] = ¼ (h[j, i+½] + h[j+1, i+½] + h[j, i−½] + h[j+1, i−½])

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 2 spatial axes.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.avg_xbwd_yfwd_2d(h).tolist()
        [[8.0, 9.0, 10.0], [13.0, 14.0, 15.0]]
    """
    return 0.25 * (
        h[..., 1:-1, 1:-1] + h[..., 2:, 1:-1] + h[..., 1:-1, :-2] + h[..., 2:, :-2]
    )


def avg_xfwd_ybwd_2d(
    h: Float[Array, "*batch Ny Nx"],
) -> Float[Array, "*batch Ny-2 Nx-2"]:
    """Four-point average, fwd in x and bwd in y, 2-D: V → U points.

    h̄[j, i+½] = ¼ (h[j+½, i] + h[j−½, i] + h[j+½, i+1] + h[j−½, i+1])

    Args:
        h: Field with its ghost ring on the trailing 2 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 2 spatial axes.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(20.0).reshape(4, 5)  # h[j, i] = 5 j + i
        >>> gridax.avg_xfwd_ybwd_2d(h).tolist()
        [[4.0, 5.0, 6.0], [9.0, 10.0, 11.0]]
    """
    return 0.25 * (
        h[..., 1:-1, 1:-1] + h[..., :-2, 1:-1] + h[..., 1:-1, 2:] + h[..., :-2, 2:]
    )


def avg_xfwd_yfwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Four-point average, fwd in x and fwd in y, 3-D: T → X points on every z-level.

    h̄[j+½, i+½] = ¼ (h[j, i] + h[j, i+1] + h[j+1, i] + h[j+1, i+1])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_xfwd_yfwd_3d(h).tolist()
        [[[29.0, 30.0, 31.0], [34.0, 35.0, 36.0]]]
    """
    return 0.25 * (
        h[..., 1:-1, 1:-1, 1:-1]
        + h[..., 1:-1, 1:-1, 2:]
        + h[..., 1:-1, 2:, 1:-1]
        + h[..., 1:-1, 2:, 2:]
    )


def avg_xbwd_ybwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Four-point average, bwd in x and bwd in y, 3-D: X → T points on every z-level.

    h̄[j, i] = ¼ (h[j+½, i+½] + h[j−½, i+½] + h[j+½, i−½] + h[j−½, i−½])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_xbwd_ybwd_3d(h).tolist()
        [[[23.0, 24.0, 25.0], [28.0, 29.0, 30.0]]]
    """
    return 0.25 * (
        h[..., 1:-1, 1:-1, 1:-1]
        + h[..., 1:-1, :-2, 1:-1]
        + h[..., 1:-1, 1:-1, :-2]
        + h[..., 1:-1, :-2, :-2]
    )


def avg_xbwd_yfwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Four-point average, bwd in x and fwd in y, 3-D: U → V points on every z-level.

    h̄[j+½, i] = ¼ (h[j, i+½] + h[j+1, i+½] + h[j, i−½] + h[j+1, i−½])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_xbwd_yfwd_3d(h).tolist()
        [[[28.0, 29.0, 30.0], [33.0, 34.0, 35.0]]]
    """
    return 0.25 * (
        h[..., 1:-1, 1:-1, 1:-1]
        + h[..., 1:-1, 2:, 1:-1]
        + h[..., 1:-1, 1:-1, :-2]
        + h[..., 1:-1, 2:, :-2]
    )


def avg_xfwd_ybwd_3d(
    h: Float[Array, "*batch Nz Ny Nx"],
) -> Float[Array, "*batch Nz-2 Ny-2 Nx-2"]:
    """Four-point average, fwd in x and bwd in y, 3-D: V → U points on every z-level.

    h̄[j, i+½] = ¼ (h[j+½, i] + h[j−½, i] + h[j+½, i+1] + h[j−½, i+1])

    Args:
        h: Field with its ghost ring on the trailing 3 axes; leading axes are batch
            axes.

    Returns:
        The raw average on the interior of all 3 spatial axes.

    Examples:
        >>> import gridax, numpy as np
        >>> h = np.arange(60.0).reshape(3, 4, 5)  # h[k, j, i] = 20 k + 5 j + i
        >>> gridax.avg_xfwd_ybwd_3d(h).tolist()
        [[[24.0, 25.0, 26.0], [29.0, 30.0, 31.0]]]
    """
    return 0.25 * (
        h[..., 1:-1, 1:-1, 1:-1]
        + h[..., 1:-1, :-2, 1:-1]
        + h[..., 1:-1, 1:-1, 2:]
        + h[..., 1:-1, :-2, 2:]
    )


# =====================================================================
# Named neighbour views (one static slice per offset)
# =====================================================================


class _Neighbours2D(NamedTuple):
    """The 3×3 neighbourhood of every interior point, one slice per offset.

    Each field is ``h[..., 1+dj : Ny-1+dj, 1+di : Nx-1+di]`` — the value at
    offset ``(dj, di)`` from interior point ``(j, i)`` — with shape
    ``(..., Ny-2, Nx-2)``, exactly the slices the raw stencils above use:

    ========  ================  ========================
    field     offset (dj, di)   slice
    ========  ================  ========================
    ``c``     ( 0,  0)          ``h[..., 1:-1, 1:-1]``
    ``e``     ( 0, +1)          ``h[..., 1:-1, 2:]``
    ``w``     ( 0, -1)          ``h[..., 1:-1, :-2]``
    ``n``     (+1,  0)          ``h[..., 2:, 1:-1]``
    ``s``     (-1,  0)          ``h[..., :-2, 1:-1]``
    ``ne``    (+1, +1)          ``h[..., 2:, 2:]``
    ``nw``    (+1, -1)          ``h[..., 2:, :-2]``
    ``se``    (-1, +1)          ``h[..., :-2, 2:]``
    ``sw``    (-1, -1)          ``h[..., :-2, :-2]``
    ========  ================  ========================

    Why: a stencil that slices the same offset twice (e.g. ``h[1:-1, 1:-1]``
    in both ``diff_x_fwd_2d(h)`` and ``diff_x_bwd_2d(h)``) computes the same forward
    values, but reverse-mode AD transposes *each* slice into its own ``pad``
    of the cotangent.  Slicing each offset once lets JAX sum the cotangents
    of that view first, so the VJP is one fused pass with one ``pad`` per
    offset.  Unused fields cost nothing (XLA drops dead slices).
    """

    c: Array
    e: Array
    w: Array
    n: Array
    s: Array
    ne: Array
    nw: Array
    se: Array
    sw: Array


def _neighbours(h: Float[Array, "... Ny Nx"]) -> _Neighbours2D:
    """Slice the nine 3×3-neighbourhood views of ``h`` once each.

    See :class:`_Neighbours2D` for the offset of each field.  All views have
    shape ``(..., Ny-2, Nx-2)``.
    """
    return _Neighbours2D(
        c=h[..., 1:-1, 1:-1],
        e=h[..., 1:-1, 2:],
        w=h[..., 1:-1, :-2],
        n=h[..., 2:, 1:-1],
        s=h[..., :-2, 1:-1],
        ne=h[..., 2:, 2:],
        nw=h[..., 2:, :-2],
        se=h[..., :-2, 2:],
        sw=h[..., :-2, :-2],
    )


def _materialize(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Keep ``x`` as its own buffer instead of fusing it into its consumers.

    Identity on values and derivatives (``jax.lax.optimization_barrier`` on
    JAX inputs, a plain identity on other backends).
    Use it on an intermediate field that the *next* stencil reads at several
    offsets, e.g. the first Laplacian of a biharmonic operator: without it
    XLA may fuse the producer into each shifted read and recompute it once
    per offset (measured ~1.5x slower forward on CPU for the biharmonic).
    """
    return optimization_barrier(x)
