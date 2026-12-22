"""Claims about arrays of one fixed size, entry by entry.

noether cannot trace gridax's operators at a symbolic size (they plan their
slices from the length), so a claim here is replayed on scalars, one per array
entry. It then holds for every value of those entries, at that size only.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any
from unittest import mock

import gridax
import jax.numpy as jnp
import noether
from gridax._src.operators import stencils


def box(f: Any, lx: Any, ly: Any) -> gridax.CartesianCGrid2D:
    """The uniform grid of a field ``[Ny, Nx]``, ghost ring included.

    ``lx`` and ``ly`` are the lengths of the interior.
    """
    ny, nx = f.shape
    return gridax.CartesianCGrid2D(Nx=nx, Ny=ny, Lx=lx, Ly=ly)


def wrapped(f: Any, width: int = 1) -> Any:
    """A periodic field with ``width`` ghost layers: ``[Ny, Nx]`` to twice as many more."""
    return jnp.pad(f, width, mode="wrap")


def without_barrier() -> Any:
    """Trace without ``jax.lax.optimization_barrier``, which noether does not know.

    It is the identity on values: it only keeps XLA from fusing two stencils.
    """
    return mock.patch.object(stencils, "optimization_barrier", lambda x: x)


def claim(
    shapes: dict[str, tuple[int, ...]],
    *,
    positive: tuple[str, ...] = (),
    never_positive: bool = False,
    false: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Claim that the decorated function is 0 for every value of its arrays.

    noether collects what the decorator returns from the module's globals, so
    decorate at the top level.

    Args:
        shapes: The shape of each argument of the function; ``()`` is a number.
        positive: The numbers that are assumed positive, such as a length.
        never_positive: Claim that the function is ``<= 0`` instead.
        false: The claim does not hold, and its proof must fail.

    Returns:
        A decorator for a function of the arrays that returns a scalar.
    """

    def register(residual: Callable[..., Any]) -> Callable[..., Any]:
        return _register(residual, shapes, positive, never_positive, false)

    return register


def _register(
    residual: Callable[..., Any],
    shapes: dict[str, tuple[int, ...]],
    positive: tuple[str, ...],
    never_positive: bool,
    false: bool,
) -> Callable[..., Any]:
    """Hand noether the scalar form of ``residual``, under its name."""
    name = residual.__name__
    entries = {
        argument: [f"{argument}{i}" for i in range(math.prod(shape))]
        if shape
        else [argument]
        for argument, shape in shapes.items()
    }
    names = [entry for group in entries.values() for entry in group]

    def on_scalars(*values: Any) -> Any:
        value = dict(zip(names, values, strict=True))
        arrays = {
            argument: jnp.stack([value[entry] for entry in entries[argument]]).reshape(
                shape
            )
            for argument, shape in shapes.items()
        }
        return residual(**arrays)

    run = noether.unrolled(on_scalars)

    def kernel(*args: Any, **kwargs: Any) -> Any:
        return run(*args, *(kwargs[entry] for entry in names[len(args) :]))

    parameter = inspect.Parameter
    kernel.__name__ = name
    kernel.__signature__ = inspect.Signature(  # noether reads the names
        [parameter(entry, parameter.POSITIONAL_OR_KEYWORD) for entry in names]
    )

    def statement(scalar: Callable[..., Any], /, **scalars: Any) -> Any:
        compare = noether.le if never_positive else noether.eq
        return compare(scalar(**scalars), 0.0)

    def is_positive(entry: str) -> Callable[..., Any]:
        def hypothesis(**scalars: Any) -> Any:
            return noether.gt(scalars[entry], 0.0)

        hypothesis.__signature__ = inspect.Signature(
            [parameter(entry, parameter.POSITIONAL_OR_KEYWORD)]
        )
        return hypothesis

    key = "never_positive" if never_positive else "is_zero"
    return noether.prove(
        kernel,
        noether.Custom(build=statement, name=key),
        shapes={entry: () for entry in names},
        assume=[is_positive(entry) for entry in positive],
        expect_fail=[f"{name}_{key}"] if false else [],
    )
