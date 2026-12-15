"""Known-value lifting for inhomogeneous Dirichlet boundary conditions.

Provides the building blocks for solving elliptic PDEs with prescribed
(non-zero) values at boundary cells and/or sparse interior locations:

The prescribed values live on the **coast ring**: the dry cells 4-adjacent
to a wet cell.  That is where :func:`~gridax.solvers.masked_laplacian` (and so
``method="cg"``) puts its homogeneous Dirichlet wall -- for ψ on the X points
of a ``Mask2D.wet(at="X", kind="strict")`` mask, the C-grid wall nodes.  Every wet
cell stays an unknown unless ``known_mask`` pins it.

:func:`coast_ring` gives the dry cells adjacent to at least one wet cell (where
the known values sit), and :func:`boundary_ring` gives the inner boundary ring
(wet cells adjacent to at least one dry cell).

:class:`SolveDomain` bundles all derived masks (coast ring, all-known
cells, effective solve domain) from a user mask and an optional known_mask.

:class:`KnownValueLifting` is the pre/post-processing wrapper for the lifting
trick.  It sandwiches any solver with RHS correction and reconstruction.
"""

from __future__ import annotations

import equinox as eqx
import gaussx_linalg
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from gridax import Mask2D
from gridax._src.solvers.iterative import masked_laplacian


# ---------------------------------------------------------------------------
# Primitive: boundary_ring
# ---------------------------------------------------------------------------


def boundary_ring(mask: Float[Array, "Ny Nx"]) -> Bool[Array, "Ny Nx"]:
    """Wet cells adjacent to at least one dry cell (the inner ring).

    Uses pad-then-slice to avoid ``jnp.roll`` wrap-around artifacts.
    JIT-compatible but intended for offline (one-shot) use — the mask
    is typically fixed at setup time.

    Args:
        mask: The binary wet/dry mask of shape [Ny, Nx]: 1 or True is wet, and
            0 or False is dry.

    Returns:
        A boolean array of shape [Ny, Nx], True at wet cells that neighbour at
        least one dry cell.

    Examples:
        In a 3 by 3 wet block inside a dry frame, the centre cell is not on the
        inner ring and the corner cells are:

        >>> import jax.numpy as jnp
        >>> mask = jnp.zeros((5, 5), dtype=bool).at[1:4, 1:4].set(True)
        >>> bool(boundary_ring(mask)[2, 2]), bool(boundary_ring(mask)[1, 1])
        (False, True)
    """
    wet = mask > 0.5
    dry = ~wet
    # padded_dry[j+1, i+1] = dry[j, i]; cells outside the array count as wet.
    padded_dry = jnp.pad(dry, pad_width=1, mode="constant", constant_values=False)
    # adjacent_to_dry[j, i] = dry[j+1, i] | dry[j-1, i] | dry[j, i+1] | dry[j, i-1]
    adjacent_to_dry = (
        # dry[j+1, i]  (north neighbour)
        padded_dry[2:, 1:-1]
        # dry[j-1, i]  (south neighbour)
        | padded_dry[:-2, 1:-1]
        # dry[j, i+1]  (east neighbour)
        | padded_dry[1:-1, 2:]
        # dry[j, i-1]  (west neighbour)
        | padded_dry[1:-1, :-2]
    )
    return wet & adjacent_to_dry


def coast_ring(mask: Float[Array, "Ny Nx"]) -> Bool[Array, "Ny Nx"]:
    """Dry cells adjacent to at least one wet cell (the coast ring).

    This is where :func:`~gridax.solvers.masked_laplacian` imposes its
    homogeneous Dirichlet wall (a dry neighbour reads as zero), so it is
    where prescribed (known) values sit.  For ψ on a ``from_interior``
    rectangle (``Mask2D.wet(at="X", kind="strict")`` wet on ``[1:-2, 1:-2]``) it is the
    C-grid wall: X rows / columns ``0`` and ``N-2`` (corners excluded).

    Uses pad-then-slice (cells outside the array count as dry), so it never
    wraps around.

    Args:
        mask: The binary wet/dry mask of shape [Ny, Nx]: 1 or True is wet, and
            0 or False is dry.

    Returns:
        A boolean array of shape [Ny, Nx], True at dry cells that neighbour at
        least one wet cell.

    Examples:
        The dry frame around a 3 by 3 wet block is the coast ring, and the
        corners of the frame are not in it:

        >>> import jax.numpy as jnp
        >>> mask = jnp.zeros((5, 5), dtype=bool).at[1:-2, 1:-2].set(True)
        >>> coast_ring(mask).astype(int)[:, :4].tolist()
        [[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0]]
    """
    wet = jnp.asarray(mask) > 0.5
    # coast = the inner ring of the dry set: dry cells 4-adjacent to a wet one
    # (boundary_ring pads with "not dry", i.e. cells outside the array are dry).
    return boundary_ring(~wet)


# ---------------------------------------------------------------------------
# SolveDomain
# ---------------------------------------------------------------------------


class SolveDomain(eqx.Module):
    """Derived masks for the lifting trick.

    The known values sit on the coast ring -- the dry cells adjacent to the
    wet mask, where ``masked_laplacian`` / ``method="cg"`` put the
    homogeneous wall -- plus any wet ``known_mask`` cells.  The effective
    solve domain is every other wet cell::

        all_known = coast_ring | (known_mask & wet)
        effective_mask = wet & ~known_mask

    Args:
        mask: The binary wet/dry mask of shape [Ny, Nx], 1 for wet and 0 for
            dry, or a Mask2D. A Mask2D gives its ψ (X-point) mask
            ``xy_corner_strict``.
        known_mask: The boolean locations of additional known values (e.g.
            sparse interior observations), of shape [Ny, Nx], or None. They
            are merged with the coast ring.

    Attributes:
        wet_mask: The wet cells.
        coast_ring: The dry cells adjacent to a wet cell, where the boundary
            values sit.
        boundary_ring: The wet cells adjacent to a dry cell (informational;
            they are unknowns).
        all_known: The cells whose value is prescribed.
        effective_mask: The wet cells that are solved for.

    Examples:
        A 3 by 3 wet block in a 5 by 5 grid has 9 unknowns and a 12-cell coast
        ring. A known interior cell takes one unknown away:

        >>> import numpy as np
        >>> mask = np.zeros((5, 5), dtype=bool)
        >>> mask[1:4, 1:4] = True
        >>> domain = SolveDomain(mask)
        >>> int(domain.effective_mask.sum()), int(domain.all_known.sum())
        (9, 12)
        >>> known = np.zeros((5, 5), dtype=bool)
        >>> known[2, 2] = True
        >>> int(SolveDomain(mask, known).effective_mask.sum())
        8
    """

    wet_mask: Bool[Array, "Ny Nx"]
    coast_ring: Bool[Array, "Ny Nx"]
    boundary_ring: Bool[Array, "Ny Nx"]
    all_known: Bool[Array, "Ny Nx"]
    effective_mask: Bool[Array, "Ny Nx"]

    def __init__(
        self,
        mask: Float[Array, "Ny Nx"] | Mask2D,
        known_mask: Bool[Array, "Ny Nx"] | None = None,
    ):
        # Keep the masks boolean: a float32 copy would downcast a weakly
        # typed float64 field it multiplies (the lifting uses jnp.where).
        if isinstance(mask, Mask2D):
            mask_arr = jnp.asarray(mask.wet(at="X", kind="strict"), dtype=bool)
        else:
            mask_arr = jnp.asarray(mask) > 0.5

        self.wet_mask = mask_arr
        self.coast_ring = coast_ring(mask_arr)
        self.boundary_ring = boundary_ring(mask_arr)

        if known_mask is not None:
            known_wet = jnp.asarray(known_mask, dtype=bool) & self.wet_mask
            self.all_known = self.coast_ring | known_wet
            self.effective_mask = self.wet_mask & ~known_wet
        else:
            self.all_known = self.coast_ring
            self.effective_mask = self.wet_mask


# ---------------------------------------------------------------------------
# KnownValueLifting
# ---------------------------------------------------------------------------


def lift_rhs(
    domain: SolveDomain,
    rhs: Float[Array, "Ny Nx"],
    known_values: Float[Array, "Ny Nx"],
    dx: float,
    dy: float,
    lambda_: float | Array,
) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
    """Functional form of :meth:`KnownValueLifting.preprocess`.

    Unlike the operator, ``lambda_`` may be a traced value, so this can be
    vmapped over layers that each carry their own Helmholtz parameter.

    Returns ``(rhs_corrected, value_lift)``; see
    :meth:`KnownValueLifting.preprocess`.
    """
    shape = rhs.shape
    # The lift lives on dry coast cells, so the stencil must read it there:
    # the 5-point operator without a mask (all-ones), on the flattened field
    unmasked = jnp.ones(shape, dtype=rhs.dtype)

    def _matvec(v: Float[Array, " n"]) -> Float[Array, " n"]:
        return masked_laplacian(v.reshape(shape), unmasked, dx, dy, lambda_).ravel()

    operator = gaussx_linalg.as_linear_operator(
        _matvec, shape=(rhs.size, rhs.size), dtype=rhs.dtype
    )
    # gaussx lifts: g~ = g on K, (b - A g~) off K (#474, gaussx#857)
    lifted, value_lift = gaussx_linalg.lift_known_values(
        operator, rhs.ravel(), domain.all_known.ravel(), known_values.ravel()
    )
    # restrict the correction to the solve cells:
    #   rhs_corrected[j, i] = f[j, i] - (A - lambda) value_lift [j, i]  on E
    rhs_corrected = jnp.where(domain.effective_mask, lifted.reshape(shape), 0.0)

    return rhs_corrected, value_lift.reshape(shape)


def reconstruct_from_lift(
    domain: SolveDomain,
    psi_hom: Float[Array, "Ny Nx"],
    value_lift: Float[Array, "Ny Nx"],
) -> Float[Array, "Ny Nx"]:
    """Functional form of :meth:`KnownValueLifting.postprocess`.

    psi = value_lift + psi_hom restricted to the effective solve domain, so
    the coast ring (dry) and the known_mask cells carry the known values.
    """
    return value_lift + jnp.where(domain.effective_mask, psi_hom, 0.0)


class KnownValueLifting(eqx.Module):
    """Pre/post-processing wrapper for the lifting trick.

    Does **not** own or call a solver.  The user builds their solver
    separately and calls it themselves.  This operator only sandwiches the
    solve with pre- and post-processing.

    The solver's unknowns must be exactly ``domain.effective_mask``, with
    zero on every other cell (``masked_laplacian`` on
    ``domain.effective_mask``: a CG or multigrid operator built on it, or,
    without a ``known_mask``, a capacitance solver built on
    ``domain.wet_mask``).
    The known values sit on the coast ring (the dry cells adjacent to the
    wet mask) and on the wet ``known_mask`` cells.

    Attributes:
        domain: The precomputed domain masks, a SolveDomain.
        dx: The grid spacing in x.
        dy: The grid spacing in y.
        lambda_: The Helmholtz parameter λ.

    Examples:
        Lift a field whose coast values are known and recover it from the
        homogeneous solve on the wet cells. The field is a random draw in the
        wet block and zero elsewhere:

        >>> import gaussx_linalg
        >>> import numpy as np
        >>> import jax.numpy as jnp
        >>> from gridax._src.solvers.iterative import masked_laplacian
        >>> from gridax._src.solvers.linear_operators import (
        ...     masked_helmholtz_operator,
        ... )
        >>> mask = np.zeros((6, 6), dtype=bool)
        >>> mask[1:-1, 1:-1] = True
        >>> lifting = KnownValueLifting(SolveDomain(mask), 1.0, 1.0, 1.0)
        >>> rng = np.random.default_rng(0)
        >>> truth = np.where(mask, rng.normal(size=(6, 6)), 0.0).astype(np.float32)
        >>> ones = jnp.ones((6, 6), dtype=jnp.float32)
        >>> rhs = masked_laplacian(jnp.asarray(truth), ones, 1.0, 1.0, 1.0)
        >>> known = np.where(np.asarray(lifting.domain.all_known), truth, 0.0)
        >>> rhs_corrected, value_lift = lifting.preprocess(rhs, known)
        >>> wet = mask.ravel()
        >>> A = masked_helmholtz_operator(mask, 1.0, 1.0, lambda_=1.0)
        >>> psi_wet = gaussx_linalg.solve(A, np.asarray(rhs_corrected).ravel()[wet])
        >>> psi_hom = jnp.zeros(36).at[wet].set(psi_wet).reshape(6, 6)
        >>> psi = lifting.postprocess(psi_hom, value_lift)
        >>> bool(np.allclose(np.asarray(psi), truth, atol=1e-5))
        True
    """

    domain: SolveDomain
    dx: float = eqx.field(static=True)
    dy: float = eqx.field(static=True)
    lambda_: float = eqx.field(static=True)

    def preprocess(
        self,
        rhs: Float[Array, "Ny Nx"],
        known_values: Float[Array, "Ny Nx"],
    ) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
        """Correct RHS for known values.

        Feed ``rhs_corrected`` to your solver, then pass both results to
        :meth:`postprocess`.

        Args:
            rhs: The original right-hand side, of shape [Ny, Nx].
            known_values: The prescribed values at the known cells, of shape
                [Ny, Nx]. Values at the other cells are ignored.

        Returns:
            A tuple ``(rhs_corrected, value_lift)``. ``rhs_corrected`` is the
            corrected right-hand side restricted to the effective solve
            domain. ``value_lift`` is the lifting function: add it to the
            homogeneous solution to get the full solution.
        """
        return lift_rhs(self.domain, rhs, known_values, self.dx, self.dy, self.lambda_)

    def postprocess(
        self,
        psi_hom: Float[Array, "Ny Nx"],
        value_lift: Float[Array, "Ny Nx"],
    ) -> Float[Array, "Ny Nx"]:
        """Reconstruct full solution from homogeneous solve + lift."""
        return reconstruct_from_lift(self.domain, psi_hom, value_lift)
