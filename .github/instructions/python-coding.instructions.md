---
applyTo: "packages/**/*.py,tests/**/*.py,scripts/**/*.py"
---

# Python Coding Standards

## Modern Python (3.12+)

- `from __future__ import annotations` at the top of every new module
- Type hints on **all** public functions, methods, and module-level variables
- Modern union syntax: `X | None` not `Optional[X]`, `X | Y` not `Union[X, Y]`
- Built-in generics: `list[int]`, `dict[str, Any]` not `List[int]`, `Dict[str, Any]`
- `pathlib.Path` over `os.path`
- f-strings for string formatting
- `equinox.Module` for grids, masks, operators, boundary conditions and solvers (immutable pytrees; a dataclass is not one); `NamedTuple` for small results
- `Enum` for fixed sets of constants
- Context managers (`with` statements) for resource handling
- Specific exception types (never bare `except:`)
- Proper exception chaining (`raise ... from ...`)
- Early returns / guard clauses to reduce nesting

## Package Preferences

No new runtime dependency without discussion; build on what finitevolX
already depends on (see "Boundaries" in `AGENTS.md`).

| Purpose | Preferred Package |
|---------|-------------------|
| Arrays, transforms | `jax` (pure `jnp` slicing for stencils; no `finitediffx` / `kernex`) |
| Modules / pytrees | `equinox` |
| Shape annotations | `jaxtyping` |
| Spectral transforms and solvers | `spectraldiffx` |
| Structured solves, preconditioners | `gaussx`, `lineax` |
| Time integration | `diffrax` |
| Construction-time mask / multigrid precomputation | `numpy`, `scipy` |
| Example-script CLI and logging (`examples` extra) | `cyclopts`, `loguru` |
| Path handling | `pathlib` (stdlib) |
| Testing | `pytest` |

## Documentation

- Module-level docstrings explaining purpose
- Function/method docstrings for all public APIs (Google style)
- A one-line docstring on every private function, class and method, except an override of a hook its base class documents; `packages/gridax/tests/test_private_docstrings.py` checks it
- Inline comments explaining *why*, not *what*
- Scientific algorithms should include Unicode equations in docstrings (e.g. `# σ² = Σ(xᵢ − μ)² / N`)
- Public classes and functions include an `Examples:` section; `packages/gridax/tests/test_docstring_examples.py` runs them as doctests

## finitevolX-Specific Standards

### Google-Style Docstrings
```python
def east_difference(
    h: Float[Array, "Nx"], grid: CartesianCGrid1D
) -> Float[Array, "Nx"]:
    """Forward difference in x: T-point -> U-point.

    δₓh[i+½] = (h[i+1] − h[i]) / Δx

    Args:
        h: The scalar h at T-points.
        grid: The grid, which gives Δx.

    Returns:
        The forward x-difference at U-points, same shape as ``h``.

    Examples:
        >>> import gridax, numpy as np
        >>> grid = gridax.CartesianCGrid1D.from_interior(4, 4.0)
        >>> east_difference(np.zeros(grid.shape), grid).shape
        (6,)
    """
```

### JAX Type Hints
- Use `jaxtyping` for array shapes: `Float[Array, "Ny Nx"]` (documentation
  only: nothing checks them at run time)
- A function of a grid is declared with `@grid_dispatch` over `@located`
  (`.claude/rules/code.md`, contract 2); what holds arrays is a `pytree_dataclass`

### Stencil Comments
Every stencil operation must include the half-index formula:
```python
# δₓh[j, i+½] = (h[j, i+1] - h[j, i]) / Δx
out = interior((h[1:-1, 2:] - h[1:-1, 1:-1]) / dx, h)
```

### Ghost-Cell Rules for All Staggered Types

All four array types (T, U, V, X) share shape `[Ny, Nx]`.  Operators write
only to `[1:-1, 1:-1]` but the ghost cells consumed differ per type:

| Operator direction | Source ghost consumed          | Slice that reads it    |
|--------------------|--------------------------------|------------------------|
| T→U (forward x)    | east ghost T `T[j, Nx-1]`     | `h[1:-1, 2:]` at last col |
| T→V (forward y)    | north ghost T `T[Ny-1, i]`    | `h[2:, 1:-1]` at last row |
| V→X (forward x)    | east ghost V `V[j, Nx-1]`     | `v[1:-1, 2:]` at last col |
| U→X (forward y)    | north ghost U `U[Ny-1, i]`    | `u[2:, 1:-1]` at last row |
| U→T (backward x)   | west ghost U `U[j, 0]`        | `u[1:-1, :-2]` at first col |
| V→T (backward y)   | south ghost V `V[0, i]`       | `v[:-2, 1:-1]` at first row |
| X→V (backward x)   | west ghost X `X[j, 0]`        | `q[1:-1, :-2]` at first col |
| X→U (backward y)   | south ghost X `X[0, i]`       | `q[:-2, 1:-1]` at first row |
| U→V                | north ghost U `U[Ny-1, i]`    | `u[2:, 1:-1]` at last row  |
| V→U                | east ghost V `V[j, Nx-1]`     | `v[1:-1, 2:]` at last col  |

**Forward operators** compute the last interior face using BC-owned ghost source
cells — this is **correct and intentional**.  **Backward operators** read
BC-owned ghost *output-type* cells for the first interior cell — the caller
**must** set these before chaining operators.

### Advection Write Region

With the default `wall="closed"`, `advect` uses `[2:-2]` /
`[2:-2, 2:-2]` (not `[1:-1]`) to avoid reading ghost flux cells
(`wall="open"` writes the full interior and computes the
wall faces from the ghost ring).  In 3-D it uses `[1:-1, 2:-2, 2:-2]` since
the z-axis is independent.  Never change this to `[1:-1, ...]` for the
horizontal dimensions.

### Array Shape Tracking
Always document array shapes in comments:
```python
# h: [Ny, Nx] - scalar field at T-points
# u: [Ny, Nx] - velocity at U-points (east faces)
# v: [Ny, Nx] - velocity at V-points (north faces)
# q: [Ny, Nx] - quantity at X-points (NE corners)
```
