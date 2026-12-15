"""Differentiable surrogates for non-smooth operations.

Adjoints break wherever ``jnp.abs``, ``jnp.maximum``, or a hard clamp appears:
those have a zero or undefined gradient at the kink, which corrupts the
reverse-mode pass that differentiable data-assimilation (4DVar, BFN) relies on.

This module provides smooth, everywhere-differentiable surrogates:

* :func:`smooth_abs` — ``√(x² + eps²)``, a rounded ``|x|`` used for
  wave speeds (e.g. the Rusanov flux, ``rusanov_flux``) and
  reconstruction smoothness weights.
* :func:`smooth_clamp` — a softplus-based ``max(x, x_min)`` with a nonzero
  gradient everywhere, used to keep layer thicknesses positive.
* :func:`smooth_max` — the generic two-argument variant of the above.

All three compute in their input's namespace (NumPy, JAX, ...); on JAX they
compose with ``jit`` / ``vmap`` / ``grad``.
The ``eps`` / ``sharpness`` knobs trade approximation error against gradient
conditioning: smaller ``eps`` (larger ``sharpness``) is closer to the
non-smooth function but has a stiffer gradient near the kink.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from jaxtyping import Float
from pipekit_array.arrays import namespace_of


if TYPE_CHECKING:
    from jaxtyping import Array
else:
    Array = np.ndarray


def _softplus(xp, z):
    """``log(1 + e^z)``, as ``jax.nn.softplus`` defines it: ``logaddexp(z, 0)``."""
    return xp.logaddexp(z, xp.zeros_like(z))


def smooth_abs(
    x: Float[Array, "..."],
    eps: float = 1e-8,
) -> Float[Array, "..."]:
    r"""Smooth approximation of ``|x|`` with a nonzero gradient at the origin.

    Computes √(x² + ε²). Unlike :func:`jax.numpy.abs`,
    whose gradient is undefined at ``x = 0``, this has the well-defined
    derivative x / √(x² + ε²) everywhere, so it is safe
    inside a differentiated RHS (e.g. the dissipation term of a Rusanov flux).

    Args:
        x: Input array.
        eps: The rounding scale ε. As ``eps -> 0`` the result approaches ``|x|``; the
            maximum deviation is ``eps`` (attained at ``x = 0``). Default ``1e-8``.

    Returns:
        ``√(x² + eps²)``, same shape as ``x``.

    Examples:
        >>> import gridax, numpy as np
        >>> gridax.smooth_abs(np.array([-2.0, 0.0, 3.0])).round(6).tolist()
        [2.0, 0.0, 3.0]
    """
    return namespace_of(x).sqrt(x * x + eps * eps)


def smooth_clamp(
    x: Float[Array, "..."],
    x_min: float | Float[Array, "..."],
    sharpness: float = 10.0,
) -> Float[Array, "..."]:
    r"""Smooth approximation of ``max(x, x_min)`` (a soft lower clamp).

    Computes x_min + softplus((x − x_min) s) / s
    with sharpness ``s``. The gradient w.r.t. ``x`` is the logistic
    σ((x − x_min) s), which is strictly positive
    everywhere — so, unlike ``jnp.maximum(x, x_min)`` (zero gradient below the
    clamp) or a hard clip, this never zeroes the backward pass. Used to keep a
    layer thickness ``h`` strictly positive without killing its sensitivity.

    Args:
        x: Input array.
        x_min: The lower bound, a float or an array. The result is always ``> x_min``
            and approaches ``max(x, x_min)`` as ``sharpness -> inf``.
        sharpness: Transition sharpness ``s``. Larger is closer to the hard clamp but
            stiffer near ``x = x_min``. Default ``10.0``.

    Returns:
        Smoothly lower-clamped ``x``.

    Examples:
        >>> import gridax, numpy as np
        >>> out = gridax.smooth_clamp(np.array([-1.0, 0.0, 1.0]), 0.0)
        >>> out.round(3).tolist()
        [0.0, 0.069, 1.0]
        >>> bool(np.all(out > 0.0))
        True
    """
    xp = namespace_of(x, x_min)
    return x_min + _softplus(xp, (x - x_min) * sharpness) / sharpness


def smooth_max(
    x: Float[Array, "..."],
    y: float | Float[Array, "..."],
    sharpness: float = 10.0,
) -> Float[Array, "..."]:
    r"""Smooth approximation of the elementwise ``max(x, y)``.

    The two-argument generalisation of :func:`smooth_clamp`:
    y + softplus((x − y) s) / s. Symmetric up to the
    softplus identity ``softplus(z) = z + softplus(-z)``; both gradients are
    strictly positive logistics, so neither argument's sensitivity is lost.

    Args:
        x: The first input, an array or a float, broadcast with ``y``.
        y: The second input, an array or a float, broadcast with ``x``.
        sharpness: Transition sharpness. Default ``10.0``.

    Returns:
        Smooth elementwise maximum of ``x`` and ``y``.

    Examples:
        >>> import gridax, numpy as np
        >>> gridax.smooth_max(np.array([-1.0, 2.0]), 0.5).round(3).tolist()
        [0.5, 2.0]
    """
    xp = namespace_of(x, y)
    return y + _softplus(xp, (x - y) * sharpness) / sharpness
