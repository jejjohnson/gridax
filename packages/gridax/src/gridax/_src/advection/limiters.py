"""Flux limiter functions for TVD (Total Variation Diminishing) reconstruction.

Each function takes the ratio of consecutive upwind differences

    r = Δ_upwind / Δ_downwind

and returns a limiter value φ(r) ∈ [0, 2] that blends between 1st-order
upwind (φ = 0) and an anti-diffusive correction.

TVD reconstruction at east face i+½:

    Positive flow (u ≥ 0):
        r   = (h[i] − h[i−1]) / (h[i+1] − h[i])
        h_L = h[i]   + ½ φ(r) (h[i+1] − h[i])

    Negative flow (u < 0):
        r   = (h[i+1] − h[i+2]) / (h[i] − h[i+1])
        h_R = h[i+1] + ½ φ(r) (h[i]   − h[i+1])

References:
    LeVeque, R. J., "Finite Volume Methods for Hyperbolic Problems", Cambridge,
    2002, §6.6.
    Sweby, P. K., "High resolution schemes using flux limiters for hyperbolic
    conservation laws", SIAM J. Numer. Anal. 21 (1984), 995-1011.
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


def minmod(r: Float[Array, "..."]) -> Float[Array, "..."]:
    """Minmod flux limiter.

    φ(r) = max(0, min(1, r))

    The most diffusive TVD limiter; uses only the minimum of the two
    consecutive slopes.  Equivalent to the most restrictive TVD limiter.

    Args:
        r: The ratio of consecutive upwind differences r.

    Returns:
        The limiter values φ(r), in [0, 1].

    Examples:
        >>> import numpy as np
        >>> from gridax import minmod
        >>> minmod(np.array([-1.0, 0.5, 2.0])).tolist()
        [0.0, 0.5, 1.0]
    """
    xp = namespace_of(r)
    return xp.maximum(0.0, xp.minimum(1.0, r))


def van_leer(r: Float[Array, "..."]) -> Float[Array, "..."]:
    """Van Leer flux limiter.

    φ(r) = (r + |r|) / (1 + |r|)

    A smooth limiter that is symmetric around r = 1.  Returns 0 for r ≤ 0
    and approaches 2 for r → ∞.

    Args:
        r: The ratio of consecutive upwind differences r.

    Returns:
        The limiter values φ(r), in [0, 2).

    Examples:
        >>> import numpy as np
        >>> from gridax import van_leer
        >>> van_leer(np.array([-1.0, 1.0, 3.0])).tolist()
        [0.0, 1.0, 1.5]
    """
    xp = namespace_of(r)
    # (r + |r|) / (1 + |r|) = 2a / (1 + a) with a = max(r, 0); a is capped at
    # 1e20 (φ = 2 to all digits) so φ(inf) = 2, not inf / inf.
    a = xp.clip(r, 0.0, 1e20)
    return 2.0 * a / (1.0 + a)


def superbee(r: Float[Array, "..."]) -> Float[Array, "..."]:
    """Superbee flux limiter.

    φ(r) = max(0, max(min(2r, 1), min(r, 2)))

    The most compressive TVD limiter; produces the sharpest fronts but can
    introduce steepening artefacts on smooth solutions.

    Args:
        r: The ratio of consecutive upwind differences r.

    Returns:
        The limiter values φ(r), in [0, 2].

    Examples:
        >>> import numpy as np
        >>> from gridax import superbee
        >>> superbee(np.array([-1.0, 0.5, 1.5, 3.0])).tolist()
        [0.0, 1.0, 1.5, 2.0]
    """
    xp = namespace_of(r)
    return xp.maximum(
        0.0,
        xp.maximum(xp.minimum(2.0 * r, 1.0), xp.minimum(r, 2.0)),
    )


def mc(r: Float[Array, "..."]) -> Float[Array, "..."]:
    """Monotonized Central (MC) flux limiter.

    φ(r) = max(0, min((1 + r)/2, 2r, 2))

    A second-order accurate limiter that is less compressive than Superbee
    and smoother than Minmod.  Sometimes called the MC limiter or
    Monotonized Central-difference limiter.

    Args:
        r: The ratio of consecutive upwind differences r.

    Returns:
        The limiter values φ(r), in [0, 2].

    Examples:
        >>> import numpy as np
        >>> from gridax import mc
        >>> mc(np.array([-1.0, 0.5, 1.0, 3.0])).tolist()
        [0.0, 0.75, 1.0, 2.0]
    """
    xp = namespace_of(r)
    return xp.maximum(
        0.0,
        xp.minimum(xp.minimum((1.0 + r) / 2.0, 2.0 * r), 2.0),
    )
