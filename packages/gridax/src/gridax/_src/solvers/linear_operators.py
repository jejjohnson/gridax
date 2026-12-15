"""The C-grid Helmholtz operator as a structured gaussx linear operator.

finitevolX solves the Helmholtz equation ``(∇² − λ) ψ = f`` with the
rectangular spectral solvers re-exported from spectraldiffx and, on masked
basins, with the capacitance method or CG on :func:`masked_laplacian`. The
same operator, written as a gaussx linear operator, also gives its
log-determinant, square root, inverse and exact masked solves through
gaussx's structured primitives (``gaussx_linalg.solve``, ``gaussx_linalg.logdet``,
``gaussx_linalg.sqrt``, ``gaussx_linalg.inv``), without materialising it.  (Not
``gaussx_linalg.diag_inv``: for a ``DiagonalizedOperator`` gaussx 0.6.5 builds the
dense ``(Ny·Nx)²`` basis; use the separable 1-D bases instead, as
``docs/notebooks/spde_prior.py`` does.) That is
what a Gaussian-process or data-assimilation prior on the model grid needs:
an SPDE (Matérn-type) precision ``Q = τ² (κ² − ∇²)^α`` built from the model's
own discrete Laplacian and land mask.

``helmholtz_operator``
    The rectangular operator as a ``gaussx_linalg.DiagonalizedOperator``: the same
    transform (FFT, orthonormal DST-I or DCT-II) and the same FD2 eigenvalues
    as ``solve_helmholtz_fft`` / ``_dst`` / ``_dct``, so ``gaussx_linalg.solve`` on it
    reproduces those solvers.

``masked_helmholtz_operator``
    The masked operator applied by :func:`masked_laplacian`, as a
    ``gaussx_linalg.MaskedOperator`` over the Dirichlet (DST-I) rectangular
    operator, with the coupling ring precomputed so ``gaussx_linalg.solve`` uses the
    capacitance method (two DST solves per right-hand side).

Both act on **flat** vectors (row-major), as every lineax operator does:
``op.mv(psi.ravel())``. The masked operator acts on the wet values only,
``psi.ravel()[mask.ravel()]``.
"""

from __future__ import annotations

import numbers

import gaussx_linalg
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Bool, Float

from gridax import Mask2D
from gridax._src.solvers.spectral import (
    dct2_eigenvalues,
    dst1_eigenvalues,
    fft_eigenvalues,
)
from gridax._src.solvers.spectral_transforms import dctn, dstn, idctn, idstn


# ---------------------------------------------------------------------------
# Orthonormal transform pairs (module-level so gaussx's static fields hash
# stably and jit does not recompile per operator instance)
# ---------------------------------------------------------------------------


def _dst1_forward(x: Float[Array, "Ny Nx"]) -> Float[Array, "Ny Nx"]:
    """The orthonormal DST-I along both axes of a field.

    Along each axis of length ``N``, with ``k`` and ``n`` from 0 to ``N − 1``:

        Xₖ = √(2/(N+1)) ∑ₙ xₙ sin(π (k+1) (n+1) / (N+1))
    """
    # orthonormal DST-I along both axes, [Ny, Nx] -> [Ny, Nx]
    return dstn(x, type=1, axes=[0, 1], norm="ortho")


def _dst1_inverse(c: Float[Array, "Ny Nx"]) -> Float[Array, "Ny Nx"]:
    """The inverse of ``_dst1_forward``, along both axes."""
    return idstn(c, type=1, axes=[0, 1], norm="ortho")


def _dct2_forward(x: Float[Array, "Ny Nx"]) -> Float[Array, "Ny Nx"]:
    """The orthonormal DCT-II along both axes of a field.

    Along each axis of length ``N``, with ``k`` and ``n`` from 0 to ``N − 1``:

        Xₖ = αₖ ∑ₙ xₙ cos(π k (2n+1) / (2N)),  α₀ = √(1/N),  αₖ = √(2/N) for k ≥ 1
    """
    # orthonormal DCT-II along both axes, [Ny, Nx] -> [Ny, Nx]
    return dctn(x, type=2, axes=[0, 1], norm="ortho")


def _dct2_inverse(c: Float[Array, "Ny Nx"]) -> Float[Array, "Ny Nx"]:
    """The inverse of ``_dct2_forward``, along both axes."""
    return idctn(c, type=2, axes=[0, 1], norm="ortho")


# 1-D FD2 eigenvalue function per rectangle BC (as the spectral solvers use)
_EIGENVALUES = {
    "fft": fft_eigenvalues,
    "dst": dst1_eigenvalues,
    "dct": dct2_eigenvalues,
}
# orthonormal (forward V, inverse V⁻¹) pairs; the FFT pair comes from
# gaussx_linalg.circulant_from_symbol
_ORTHO_PAIRS = {
    "dst": (_dst1_forward, _dst1_inverse),
    "dct": (_dct2_forward, _dct2_inverse),
}


def _sign_tags(lambda_: float | Array) -> frozenset[object]:
    """``negative_semidefinite_tag`` when ``λ`` is a concrete number ``≥ 0``."""
    if isinstance(lambda_, numbers.Real) and lambda_ >= 0:
        return frozenset({lx.negative_semidefinite_tag})
    return frozenset()


# ---------------------------------------------------------------------------
# Public constructors
# ---------------------------------------------------------------------------


def helmholtz_operator(
    shape: tuple[int, int],
    dx: float,
    dy: float,
    lambda_: float = 0.0,
    bc: str = "fft",
) -> gaussx_linalg.DiagonalizedOperator:
    r"""The rectangular Helmholtz operator ``(∇² − λ)`` as a gaussx operator.

    The 5-point FD2 Laplacian on a rectangle with periodic (``"fft"``),
    homogeneous Dirichlet (``"dst"``, DST-I) or homogeneous Neumann
    (``"dct"``, DCT-II) boundaries is diagonalised by that transform:

    ``A = V⁻¹ Λ V``,  ``Λ[j, i] = Λʸ_j + Λˣ_i − λ``

    with the same eigenvalues (``fft_eigenvalues``, ``dst1_eigenvalues``,
    ``dct2_eigenvalues``) as the spectral solvers, so ``gaussx_linalg.solve(A, f)``
    equals ``solve_helmholtz_{bc}(f, dx, dy, λ)``. ``gaussx_linalg.logdet``,
    ``gaussx_linalg.sqrt``, ``gaussx_linalg.inv`` and ``gaussx_linalg.trace`` are elementwise in
    ``Λ`` (``gaussx_linalg.diag_inv`` is not: it densifies), and the algebra stays
    closed (``-A``, ``A - c I``, ``c A``), so a
    PSD ``κ² − ∇²`` is ``-helmholtz_operator(..., lambda_=κ²)``.

    Args:
        shape: The field shape ``(Ny, Nx)``. The operator acts on flat vectors
            of length ``Ny·Nx`` (row-major), the layout the spectral solvers
            use.
        dx: The grid spacing in x.
        dy: The grid spacing in y.
        lambda_: The Helmholtz parameter λ ≥ 0 (contract 5). Default ``0``
            (Poisson). A concrete λ ≥ 0 tags the operator negative
            semidefinite.
        bc: The rectangle boundary condition, one of ``"fft"`` (periodic),
            ``"dst"`` (Dirichlet, DST-I) or ``"dct"`` (Neumann, DCT-II), as
            for the spectral solvers.

    Returns:
        A symmetric ``gaussx_linalg.DiagonalizedOperator`` of size ``(Ny·Nx,
        Ny·Nx)``, never materialised.

    Raises:
        ValueError: If ``bc`` is not ``"fft"``, ``"dst"`` or ``"dct"``.

    Notes:
        **The Poisson null mode.** With λ = 0 and ``bc="fft"`` or ``"dct"``
        the constant is in the null space: ``Λ[0, 0] = 0``. gaussx treats an
        exactly-zero eigenvalue as the pseudo-inverse (a zero coefficient), so
        ``gaussx_linalg.solve`` and ``gaussx_linalg.inv`` return the zero-mean solution (the
        same gauge as ``solve_helmholtz_fft`` / ``_dct``) and stay finite,
        while ``gaussx_linalg.logdet`` is ``-inf`` (the ``slogdet`` convention for a
        singular operator). Use λ > 0 (or ``bc="dst"``) for a log-determinant.
        A right-hand side with a non-zero mean has no solution; the
        pseudo-inverse silently drops that mean, exactly as the spectral
        solvers do.

    Examples:
        The Dirichlet operator with λ = 1 solves a right-hand side with zero
        residual and has a positive log-determinant of ``-A``:

        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> A = helmholtz_operator((4, 5), 1.0, 1.0, lambda_=1.0, bc="dst")
        >>> f = (np.arange(20.0) - 9.5).reshape(4, 5).astype(np.float32)
        >>> psi = np.asarray(gaussx_linalg.solve(A, f.ravel())).reshape(4, 5)
        >>> bool(np.allclose(np.asarray(A.mv(jnp.asarray(psi.ravel()))), f.ravel()))
        True
        >>> bool(gaussx_linalg.logdet(-A) > 0)
        True

        The periodic Poisson operator has the constant in its null space, so
        the solve returns the zero-mean solution:

        >>> B = helmholtz_operator((4, 5), 1.0, 1.0, lambda_=0.0, bc="fft")
        >>> phi = np.asarray(gaussx_linalg.solve(B, f.ravel())).reshape(4, 5)
        >>> bool(np.isclose(phi.mean(), 0.0))
        True
    """
    if bc not in _EIGENVALUES:
        raise ValueError(f"bc must be 'fft', 'dst', or 'dct'; got {bc!r}")
    ny, nx = (int(n) for n in shape)
    eig_1d = _EIGENVALUES[bc]
    # Λ[j, i] = Λʸ_j + Λˣ_i - λ, [Ny, Nx]
    eigenvalues = eig_1d(ny, dy)[:, None] + eig_1d(nx, dx)[None, :] - lambda_
    if bc == "fft":
        # A x = ifft2(Λ ⊙ fft2(x)); gaussx checks Λ is conjugate-even (real here)
        return gaussx_linalg.circulant_from_symbol(
            eigenvalues, tags=_sign_tags(lambda_)
        )
    forward, inverse = _ORTHO_PAIRS[bc]
    return gaussx_linalg.DiagonalizedOperator(
        eigenvalues,
        forward,
        inverse,
        (ny, nx),
        normal=True,
        tags=_sign_tags(lambda_),
    )


def masked_helmholtz_operator(
    mask: Float[Array, "Ny Nx"] | Bool[Array, "Ny Nx"] | Mask2D,
    dx: float,
    dy: float,
    lambda_: float = 0.0,
    bc: str = "dst",
) -> gaussx_linalg.MaskedOperator:
    r"""The masked Helmholtz operator of :func:`masked_laplacian` as a gaussx operator.

    ``masked_laplacian`` applies the 5-point ``(∇² − λ)`` to ``ψ`` zeroed
    outside the mask and outside the array (homogeneous Dirichlet on the
    coast and one node beyond the array edge) and keeps the wet rows. As a
    matrix that is the wet sub-block ``A[m][:, m]`` of the Dirichlet
    rectangular operator ``A`` (:func:`helmholtz_operator` with
    ``bc="dst"``). This returns that sub-block as a ``gaussx_linalg.MaskedOperator``
    acting on the wet values only, with the coupling ring (the dry cells the
    stencil reaches) precomputed, so ``gaussx_linalg.solve`` is the capacitance
    method: exact, two DST solves per right-hand side.

    The mask is concrete and the construction runs on the host (it builds
    the ``|C| × |C|`` capacitance factorisation); build it once per geometry
    and reuse it, like ``build_capacitance_solver``.

    Args:
        mask: The wet cells, a boolean array of shape [Ny, Nx] (``True`` or
            ``1`` is wet), or a Mask2D. A Mask2D contributes its
            ``xy_corner_strict`` (ψ-point) mask, as in ``masked_laplacian``.
        dx: The grid spacing in x.
        dy: The grid spacing in y.
        lambda_: The Helmholtz parameter λ ≥ 0. Default ``0`` (Poisson); the
            Dirichlet base operator is non-singular at λ = 0.
        bc: The rectangular base operator whose solves the capacitance method
            uses, one of ``"dst"``, ``"fft"`` or ``"dct"``. The base enters the
            masked block only through cells beyond the array edge: with
            ``"dst"`` (default) the block is exactly ``masked_laplacian``'s;
            ``"fft"`` (periodic wrap) and ``"dct"`` give the same block only
            when no wet cell touches the array edge. A singular base
            (``"fft"`` / ``"dct"`` at λ = 0) is handled exactly by gaussx (it
            borders the capacitance system with the base's null vector).

    Returns:
        A ``gaussx_linalg.MaskedOperator`` of size ``(n_wet, n_wet)`` with
        ``n_wet = mask.sum()``. Its vectors are ``psi.ravel()[mask.ravel()]``.

    Examples:
        Solve a masked Helmholtz problem on a 4 by 4 wet basin inside a dry
        ring. The solution is zero on the dry cells:

        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> mask = np.zeros((6, 6), dtype=bool)
        >>> mask[1:-1, 1:-1] = True
        >>> M = masked_helmholtz_operator(mask, 1.0, 1.0, lambda_=1.0)
        >>> M.in_size()
        16
        >>> wet = mask.ravel()
        >>> psi_wet = gaussx_linalg.solve(M, np.ones((6, 6)).ravel()[wet])
        >>> psi = jnp.zeros(mask.size).at[wet].set(psi_wet).reshape(mask.shape)
        >>> bool(np.allclose(np.asarray(psi)[~mask], 0.0))
        True
    """
    if isinstance(mask, Mask2D):
        mask = mask.wet(at="X", kind="strict")
    wet = np.asarray(mask).astype(bool)  # [Ny, Nx], concrete
    # B = (∇² - λ) on the rectangle; "dst" matches masked_laplacian's zero pad
    base = helmholtz_operator(wet.shape, dx, dy, lambda_=lambda_, bc=bc)
    flat = jnp.asarray(wet.ravel())  # [Ny*Nx], the unknowns
    # Coupling set: the dry cells the stencil of a wet cell reaches (the coast
    # ring), wrapping around the array only for the periodic base.
    coupling = gaussx_linalg.grid_coupling_indices(
        jnp.asarray(wet), periodic=bc == "fft"
    )
    return gaussx_linalg.MaskedOperator(
        base,
        flat,
        flat,
        coupling_indices=coupling,
        tags=_sign_tags(lambda_) | {lx.symmetric_tag},
    )
