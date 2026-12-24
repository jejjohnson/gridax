---
paths:
  - "packages/*/src/**"
  - "scripts/**"
---

# Code

## Module map

| Area | Path (under `gridax/_src/`) | Owns |
|---|---|---|
| Grids | `gridax/_src/grid/` | `ArakawaCGrid*` (topology) → `CurvilinearGrid*` (uniform metric) → `CartesianCGrid1D/2D/3D`, `SphericalCGrid2D/3D` (`base.py`, `cartesian.py`, `spherical.py`), and beside them the collocated `CollocatedGrid*` → `CartesianAGrid1D/2D/3D`, `SphericalAGrid2D` (`collocated.py`: T points only, no ghost ring, irregular axes, `agrid_from` a raster); `agrid.staggered()` and `cgrid.collocated()` convert between the two, through `StretchedCGrid1D/2D/3D` (`stretched.py`) where an axis is irregular: frozen dataclasses built with NumPy, registered as JAX pytrees by `gridax/_src/pytree.py` once JAX is imported |
| Located fields | `gridax/_src/fields/` (public: `gridax.CField`, `gridax.combine`, `gridax.fields`), `gridax/_src/grid/points.py` | `CField`: an array with named dims and a stagger per axis, its array the only pytree leaf; `combine` and the element-wise functions, which raise `StaggerMismatchError` on fields at different points; the pipekit adapter (`adapter.py`, registered by `import gridax`); the point names and their staggers |
| Masks | `gridax/_src/mask/` | `Mask1D/2D/3D` (`cartesian.py`), frozen NumPy dataclasses like the grids: staggered wet masks, `StencilCapability*`, and what is derived from them on request, so it works on a traced mask and is not stored (`MaskBase` in `base.py`): stencil tiers, coastal ghosts, coast classification; numpy / scipy construction helpers (`utils.py`) |
| Analysis kernels | `gridax/_src/analysis/` (public: `gridax.analysis`) | The finite difference along one axis of a collocated array (`difference`) and axis remapping (`remap_axis`, `remap_axis_columns`), array-API code that runs on NumPy, JAX or any backend |
| Layer 0: coefficients | `gridax/_src/stencils/coefficients.py` (public: `gridax.stencils`) | `difference_offsets` / `difference_coeffs`: offsets and exact coefficients from the Taylor conditions, for point values or cell averages (`data=`), collocated or staggered (`method="staggered"`, `bias=`); `weno_stencils`, `optimal_weights`, `smoothness_matrix` (the linear parts of WENO); `nonuniform_coeffs` |
| Layer 1: raw stencils | `gridax/_src/operators/stencils.py`, `gridax/_src/stencils/staggered.py`, `gridax/_src/operators/_ghost.py` (public: `gridax.stencils`) | `<op>_<axis>_<side>_<d>d` index arithmetic with no metric and no padding, on any backend; `staggered_difference` / `staggered_average` for fourth and sixth order; `interior` pads a result back to the full shape |
| Schemes | `gridax/_src/schemes/` (public: `gridax.schemes`) | `Scheme` and `Tier`, and `Centred`, `Biased`, `Upwind`, `WENO`, `TVD`; a scheme writes `order` and `tiers()`, and its footprint, halo and exact weights are derived; `Adaptive(scheme, edges=, mask=)` says what it does at the edges and next to dry points, and an operation reads it through `policies()` |
| Layer 2: canonical functions | `gridax/_src/operators/{moves,calculus,coriolis,jacobian,momentum,diagnostics,reductions}.py`, `gridax/_src/advection/{advect,reconstruct,vertical}.py`, `gridax/_src/diffusion/{diffuse,stress}.py`; `gridax/_src/api.py` | `op(fields…, grid, *, scheme=…, mask=None)`, one per operation (ADR 1, `docs/design/adr/0001-canonical-functions.md`): `difference`, `interpolate`, `divergence`, `curl`, `laplacian`, `advect`, `reconstruct`, `diffuse`, `biharmonic`, `coriolis`, `advect_momentum`, `pv_flux`, `arakawa_jacobian`, `kinetic_energy`, `shear_strain`, `tensor_strain`, `qg_potential_vorticity`, `area_sum`, …; the pointwise diagnostics and the array helpers beside them (`enstrophy`, `okubo_weiss`, `upwind_flux`, `gridax.advection.kernels`) take no grid |
| Layer 3: the binding | `gridax/_src/gridops.py` | `GridOps(grid, mask)`, a method per canonical function, generated from `OPERATIONS`; it is the only one (#493), and the classes `Difference2D`, `Advection2D`, … the tests name are `tests/fixtures/bindings.py` |
| Boundary conditions | `gridax/_src/boundary/` | One-face atoms `Dirichlet` … `Slip` (`atoms.py`), `BC` and `fill_ghosts` (`fill.py`), presets by physical role as its classmethods; the regions of a field, `interior`, `embed`, `select`, `apply_mask` (`regions.py`) |
| Solvers | `solvers/` (public: `gridax.solvers`, the `jax` extra) | Spectral solvers re-exported from spectraldiffx (`spectral.py`, `spectral_transforms.py`); capacitance wrapper (`elliptic.py`; the `streamfunction_from_vorticity` / `pressure_from_divergence` / `pv_inversion` wrappers moved to `sesmax_core.gfd`, #475); the T-point `masked_laplacian`, `masked_neumann_laplacian`, `masked_face_dirichlet_laplacian`, `wet_components`, `project_zero_mean` (`iterative.py`); `make_spectral_preconditioner` (`preconditioners.py`); CG itself is gaussx's (`gaussx_linalg.linear_solve_with_info` with `gaussx_linalg.CGSolver`); `MultigridSolver` (`multigrid.py`); known-value lifting (`inhomogeneous.py`); tridiagonal solve re-exported from gaussx (`tridiagonal.py`); the dtype rule `check_dtype` (`dtype.py`) |
| Time integration | not here | `solve_ocean_pde` moved to `sesmax_core.solve_pde` (#475); the time steppers live in `integrix.march`, the semi-Lagrangian scheme included (#476, with `gridax.t_point_coordinates` for its nodes), and gridax has no alias for them; `gridax/_src/pipekit/timestep.py` imports `integrix.march` directly |
| Vertical, forcing | not here | forcing, vertical modes, `multilayer` and the barotropic filter are `sesmax_core.forcing` and `sesmax_core.vertical` (#422); new forcing goes to sesmax-core |
| pipekit layer (Tier B) | `pipekit/` (public: `gridax.pipekit`) | `FVXOperator` / `GridOperator` on `pipekit_jax.JaxOperator` (each with a `halo`), `graph_halo`, `over_leading`, `check_operator` (`gridax.pipekit.testing`); behind the `pipekit` extra, never imported by `import gridax` |
| Shared | `gridax/_src/pytree.py`, `gridax/_src/api.py` (`grid_dispatch`: the canonical functions dispatch on the grid type; `SUPPORT` lists the grid types of each); constants from geophysix | `pytree_dataclass` (see Boundaries); physical constants are geophysix records (`geophysix.earth.SPHERE`, `WGS84`, `geophysix.constants.STANDARD`), used as parameter defaults only (contract 6). The Coriolis helpers and the linear equation of state are `geophysix.rotation` and `geophysix.seawater` (#446), and gridax has no alias for them |

## What gridax is built on

Each foundation brings a rule. Breaking one runs fine on one example and
fails under a transform, in float32, near a coast, or in someone else's
model.

| Library | gridax uses it for | The rule it brings |
|---|---|---|
| **jax** | Arrays, `jit`, `vmap`, `grad`, `lax.fori_loop` (multigrid V-cycles) | Pure functions; `.at[...].set` instead of mutation; no Python control flow on traced values; build outputs with the input's dtype (`interior` uses `jnp.result_type`). |
| **equinox** | The solvers and pipekit operators (`gridax.solvers`, `gridax.pipekit`) are `eqx.Module`s; `eqx.filter_vmap` (the layer `vmap`) | Never a plain dataclass or class for anything holding arrays. In gridax (grids, masks, operators, BCs) that is a `pytree_dataclass` (`gridax/_src/pytree.py`): settings that pick a code path or a shape are `static_field()` (e.g. `Extrapolation.order`, the grid sizes), a hand-written `__init__` may precompute, and `__check_init__` validates. In `gridax.solvers` and `gridax.pipekit` it is an `eqx.Module`, with `eqx.field(static=True)` for settings. An operator holds its grid, its mask and any precomputed hierarchy as fields, built once in `__init__`. |
| **jaxtyping** | Shape annotations (`Float[Array, "Ny Nx"]`) | Annotate public array arguments and returns; shape strings stay quoted (`UP037` and `F722` are off for that reason). They are documentation: nothing checks them at run time, and `tests/test_public_names.py` checks that they resolve. |
| **lineax** | The operators the solvers build on (`helmholtz_operator`, the multigrid levels) | Elliptic operators here are negative (semi)definite: tag them `negative_semidefinite_tag`; a preconditioner approximates `A⁻¹`, and gaussx's CG solves `(−A) x = −b`, so it takes `−M⁻¹`. |
| **diffrax** | Nothing directly; the steppers of `integrix.march` are diffrax solvers | gridax holds no solver of its own: the integrators are `integrix.march`'s, and a new one goes there; a forcing lives inside the vector field, not as an extra diffrax term. |
| **spectraldiffx** | DCT / DST / FFT, spectral Poisson / Helmholtz solvers, eigenvalues, capacitance solver | Re-export or call; never re-implement a spectral solve or its eigenvalues. |
| **gaussx** | Tridiagonal solves, CG (`linear_solve_with_info`, `CGSolver`), Nyström and multigrid preconditioning | Structured solves, CG and low-rank preconditioners come from gaussx, not a hand-written `jnp.linalg` routine. |
| **numpy / scipy** | Construction-time mask and multigrid precomputation | Concrete values only (see Boundaries). |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| Hand-typed stencil weights (`-1.0 / 12.0`, a WENO table) | `Scheme.weights`; `gridax.stencils.difference_coeffs(offsets, n, data="point" \| "cell")`, `weno_stencils`, `optimal_weights`, `smoothness_matrix`: exact, and pinned by test |
| `h[1:-1, 2:] - h[1:-1, 1:-1]`, `0.5 * (h[1:-1, 1:-1] + h[2:, 1:-1])` | the raw stencils `<op>_<axis>_<side>_<d>d` (`diff_x_fwd_2d`, `avg_y_bwd_3d`, `avg_xfwd_yfwd_2d`, …): they read the trailing `d` axes of `[*batch, *spatial]`, trim every spatial axis and shift along `<axis>` |
| `out = jnp.zeros_like(h); out = out.at[1:-1, 1:-1].set(...)` | inside gridax `interior(values, like)` of `operators/_ghost.py` (`gridax.stencils.interior`; `ghost=2` for advection) |
| `f[1:-1, 1:-1]`, a ghost row, a wall row, `jnp.where(mask.wet(...), f, 0)` | `gridax.interior(f, grid)` and its inverse `embed`, `gridax.select(f, grid, "north")`, `gridax.apply_mask(f, mask, at="U")` |
| A gradient, divergence, curl or Laplacian | `gridax.gradient`, `divergence`, `curl`, `laplacian`, `grad_perp` `(…, grid, mask=mask)` on any grid, staggered or collocated, Cartesian or spherical (`operators/calculus.py`); `gridax.analysis.difference` along one axis of a bare collocated array |
| Moving a field between T / U / V / X points | `gridax.interpolate(f, grid, src="T", dst="U", mask=mask)`, `gridax.difference(f, grid, axis="x", src="T", dst="U", mask=mask)` on any C-grid (the tables of moves are in `operators/triples.py`) |
| A flux-form advective tendency, upwind / WENO / TVD face values | `gridax.advect(q, u, v, grid, scheme=, mask=)`, `gridax.reconstruct(q, u, grid, axis=, scheme=, mask=)` with a scheme of `gridax.schemes` (`Upwind(k)` \| `Centred(k)` \| `Biased(k, side)` \| `WENO(k)` \| `TVD(limiter)`, alone or in `Adaptive`), `upwind_flux`, the `weno_*` / `linear_*` stencils of `gridax.advection.kernels`, the limiters `minmod` / `van_leer` / `superbee` / `mc`, `rusanov_flux` |
| The z terms of a 3-D tracer equation | `advect_vertical(q, w, grid, scheme=)` with w at W, `diffuse_vertical(f, grid, kappa=)` |
| Harmonic / biharmonic diffusion, an eddy viscosity for momentum, momentum advection, the vortex force, Coriolis | `diffuse`, `biharmonic`, `stress_divergence` / `biharmonic_stress_divergence` (∇·(2νE) for a field ν), `advect_momentum`, `vortex_force` (`form="arakawa_lamb"` keeps energy and potential enstrophy), `coriolis` |
| Kinetic energy, PV, enstrophy, strain, Okubo–Weiss, an Arakawa Jacobian | `kinetic_energy`, `sw_potential_vorticity`, `qg_potential_vorticity`, `okubo_weiss_parameter`, `arakawa_jacobian`; pointwise `enstrophy`, `okubo_weiss`, … |
| Element-wise maths on fields that know their point | `gridax.combine`, `gridax.fields` (`sqrt`, `where`, `clip`, …) on `gridax.CField`; `f.like(array)` for a full array |
| Moving an A-grid field to a C-grid, or back | `gridax.stagger(f, agrid, dst="U", bc=…)`, `gridax.collocate(f, cgrid, src="U")` (`operators/conversions.py`; they warn `LossyConversionWarning` unless T to T) |
| Filling ghost cells, and the dry points behind a coast | `gridax.fill_ghosts(f, grid, gridax.BC(x=gridax.Dirichlet(0.0), …), mask=mask)` with `Dirichlet` / `Neumann` / `Periodic` / …, or a preset: `BC.no_flux()`, `BC.zero()`, `BC.periodic("x")`, `BC.wall_normal()`, `BC.wall_tendency()`, `BC.wall_tangential(slip=)`, joined with `\|` |
| Land / ocean masks, coastal stencil fallback | `Mask2D.from_mask` (or `from_center`, `from_u_face`, …), `mask.tiers(axis)` (the widest stencil per point), `mask.coast_ghosts(axis, side)` (the dry points behind a coast), `StencilCapability2D` |
| Area / volume integrals and masked means | `area_sum`, `area_mean`, `volume_mean`, `masked_mean`, `masked_moments`: the sums and means dispatch on the grid type (`mask=` is a keyword) |
| A Poisson / Helmholtz solve | `solve_helmholtz_dst` / `_dct` / `_fft` (spectraldiffx) on a rectangle; `build_capacitance_solver`, gaussx's CG (`gaussx_linalg.linear_solve_with_info` with `gaussx_linalg.CGSolver`) with `make_spectral_preconditioner` or `build_multigrid_solver(...).as_preconditioner()`, or `build_multigrid_solver` on its own on a masked domain; the one-call wrappers `streamfunction_from_vorticity`, `pressure_from_divergence`, `pv_inversion` live in sesmax-core (`sesmax_core.gfd`) |
| A DCT / DST | `dct`, `dst`, `dctn`, … (spectraldiffx, scipy's unnormalised convention) |
| A tridiagonal (Thomas) solve | `gaussx_linalg.tridiagonal_solve`, `gaussx_linalg.tridiagonal_solve_batched` |
| A CG loop or a Nyström preconditioner | `gaussx_linalg.linear_solve_with_info` with `gaussx_linalg.CGSolver`, `gaussx_linalg.NystromPreconditioner`, `make_spectral_preconditioner`, `MultigridSolver.as_preconditioner()` |
| An RK / multistep / IMEX time loop | `integrix.march`: `rk3_ssp_step`, `ab2_step`, `imex_ssp2_step`, …, the diffrax solvers (with `sesmax_core.solve_pde.solve_ocean_pde` for a tendency BC), or `AB2Solver` / `LeapfrogRAFSolver` / `SplitExplicitRKSolver` with `integrix.march.run` |
| Applying a 2-D operator to every layer | `jax.vmap(fn)` (or `sesmax_core.vertical.multilayer`); vertical modes with `sesmax_core.vertical.decompose_vertical_modes`, `layer_to_mode` |
| Wind stress, bottom drag, sponge damping | `sesmax_core.forcing`: `WindStress2D`, `LinearDrag2D`, `QuadraticDrag2D`, `RayleighDamping2D` (and `3D`), composed with `ForcingSum` / `ForcingProduct` |
| `jnp.abs` / `jnp.maximum` / `jnp.clip` on a path you differentiate | `smooth_abs`, `smooth_max`, `smooth_clamp` |
| Golden-output or input fixtures in a test | `tests/fixtures/inputs.py` (`make_grid_2d`, `make_mask_2d`, `make_h_field_2d`, …), `tests/fixtures/_helpers.py` (`assert_matches_golden`) |

## The contracts

The long form, with figures, is in `docs/cgrid_discretization.md`,
`docs/stencils.md`, `docs/masks.md` and `docs/boundary_conditions.md`.

### 1. The C-grid: shapes, staggering and ghost cells

- All arrays have total shape `[Ny, Nx]` (`[Nx]` in 1-D, `[Nz, Ny, Nx]` in
  3-D). The physical interior is `[1:-1, 1:-1]`; one ghost ring on each side
  is reserved for boundary conditions. Grids are built with
  `CartesianCGrid2D.from_interior(nx, ny, Lx, Ly)`, which adds the ring.
- The 2-D Cartesian operators, diagnostics and BCs also take leading batch
  axes, `[*batch, Ny, Nx]` (annotated `"*batch Ny Nx"`): slice and index
  the trailing two axes with a `...` prefix (`h[..., 1:-1, 2:]`,
  `field.at[..., 0, :]`), reduce over `axis=(-2, -1)`, and let `interior`
  pad (it pads only the axes that lost a ghost ring).
  `tests/test_batch_dims.py` checks every entry point annotated `*batch`
  against a loop over members.
- Same-index colocation:
  - `T[j, i]` → cell centre `(j, i)`
  - `U[j, i]` → east face `(j, i+1/2)`
  - `V[j, i]` → north face `(j+1/2, i)`
  - `X[j, i]` → NE corner `(j+1/2, i+1/2)`
- In 3-D only the horizontal axes are staggered; `k = 0` and `k = Nz-1` are
  ghost slabs. Multilayer fields `[nl, Ny, Nx]` have **no** ghost layers:
  lift a 2-D operator with `jax.vmap` rather than using a 3-D grid
  (`docs/multilayer_vs_3d.md`).

All four types share the `[Ny, Nx]` shape, but the meaning of the ghost ring
differs ("BC-owned" cells must be filled by the caller before a chained
operator reads them; "outside domain" cells have no physical meaning):

| Type | West ghost `[:,0]` | East ghost `[:,Nx-1]` | South ghost `[0,:]` | North ghost `[Ny-1,:]` |
|------|--------------------|-----------------------|---------------------|------------------------|
| T    | west BC T-cell     | east BC T-cell        | south BC T-cell     | north BC T-cell        |
| U    | west boundary face (BC-owned) | outside domain | south ghost U-row (BC-owned) | north ghost U-row (BC-owned) |
| V    | west ghost V-col (BC-owned)  | east ghost V-col (BC-owned) | south boundary face (BC-owned) | outside domain |
| X    | west ghost X-col (BC-owned)  | outside domain        | south ghost X-row (BC-owned) | outside domain |

Key asymmetry of the same-index convention:

- **Forward operators** (T→U, T→V, T→X) write to `[1:-1, 1:-1]`; the last
  interior column / row reads the `+`-direction ghost of the source (east
  ghost T for T→U, north ghost T for T→V, the NE corner ghost for T→X).
- **Backward operators** (U→T, V→T, X→T) write to `[1:-1, 1:-1]`; the first
  interior column / row reads the `−`-direction ghost of the source (west
  ghost U-face for U→T, south ghost V-face for V→T). No forward operator
  sets that ghost: the caller must, via a BC.
- **Cross operators** (U→V, V→U, U→X, V→X, X→U, X→V) follow the same
  pattern: the last interior output reads the far-side ghost of the source.

Stencil slices, each the same shape as `[1:-1, 1:-1]`:

Written for `[Ny, Nx]` below; in code, prefix each with `...`
(`arr[..., 1:-1, 2:]`) so leading batch axes pass through.

| Slice pattern | Meaning (j = row, i = col) |
|---|---|
| `arr[1:-1, 1:-1]` | interior at `(j, i)` |
| `arr[1:-1, 2:]` | one step east `i+1` |
| `arr[1:-1, :-2]` | one step west `i-1` |
| `arr[2:, 1:-1]` | one step north `j+1` |
| `arr[:-2, 1:-1]` | one step south `j-1` |

```
# forward  diff_x_T_to_U:  dh[j, i+1/2] = (h[j, i+1] - h[j, i]) / dx
interior((h[1:-1, 2:] - h[1:-1, 1:-1]) / dx, h)
# forward  diff_y_U_to_X:  du[j+1/2, i+1/2] = (u[j+1, i] - u[j, i]) / dy
interior((u[2:, 1:-1] - u[1:-1, 1:-1]) / dy, u)
# backward diff_x_U_to_T:  du[j, i] = (u[j, i+1/2] - u[j, i-1/2]) / dx
interior((u[1:-1, 1:-1] - u[1:-1, :-2]) / dx, u)
# backward diff_y_X_to_U:  dq[j, i+1/2] = (q[j+1/2, i+1/2] - q[j-1/2, i+1/2]) / dy
interior((q[1:-1, 1:-1] - q[:-2, 1:-1]) / dy, q)
```

Without BCs, `diff_x_U_to_T` at `i = 1` sees a zero west ghost U-face and
returns `(u[j, 1] - 0) / dx`. That is the **expected** behaviour, not a bug:
apply BCs to intermediate fields before chaining operators.

### 2. Operators: the interior idiom and the layers

- **Write only the interior.** An operator returns an array of the input's
  shape, written only on `[1:-1, 1:-1]` (via `interior(values, like)`), with
  a zero ghost ring. The caller owns boundary conditions.
- **Advection is the exception.** `advect` writes `[2:-2]` /
  `[2:-2, 2:-2]` (`interior(..., ghost=2)`) under the default
  `wall="closed"`, so it never reads ghost flux cells; in 3-D it writes
  `[1:-1, 2:-2, 2:-2]` (z-levels are independent). Never widen the
  closed-wall horizontal write region to `[1:-1, ...]`.
- **Closed walls by default.** Advection writes the tendency only on the
  strict interior and treats the four domain walls as no-flux; diffusion
  leaves the wall-face fluxes at zero. `wall="open"` on `advect` and `diffuse` instead computes the wall faces from the caller-filled
  ghost ring (first-order upwind for advection, `κ (h_edge − h_ghost) / dx`
  for diffusion; open advection then writes the full interior), so
  Dirichlet / outflow / periodic BCs drive transport while the flux stays
  single-valued (mass is conserved exactly). It raises
  `NotImplementedError` together with a mask.
- **Layer 1 raw stencils** are pure index arithmetic on the full array,
  returning interior-sized results with no metric and no padding; the
  caller scales by any metric (`dx`, `R cos φ dλ`, …) and pads with
  `interior`.
- **A canonical function** is declared with `@grid_dispatch` (`_src/api.py`) over `@located(out, f=…)` (`_src/fields/located.py`), which names the point of every field argument and of the result, and is listed in `SUPPORT`; its implementations work on arrays only.
- **Layer 2 functions** are the canonical form: one per operation, with `grid` positional wherever values move between points or the metric enters (never loose `dx, dy`), and `mask=` a keyword (ADR 1). One name serves every rank and geometry: the type of the grid picks the implementation.
- **Layer 3 is `GridOps`**, whose methods are generated from `OPERATIONS`. Don't
  add an operator class.
- **Comment every stencil with its half-index formula** and track shapes in
  comments (`# [Ny, Nx]`).
- **Write stencils that lower to one fused pass**, forward and VJP: slice
  each offset once (bind the views, or `_neighbours(h)` for the 3x3
  neighbourhood) instead of re-slicing per sub-expression; don't build a
  full-size `zeros().at[...].set()` intermediate only to slice it again
  (compute the faces you need and `pad` the result); `_materialize` an
  intermediate the next stencil reads at several offsets. Keep the
  composed form's arithmetic and name it in a comment so readers see the
  equivalence. `docs/performance.md` has the rules and the measurements;
  benchmark with `scripts/benchmark_operators.py`.

### 3. Masks

- Build masks once, eagerly, from a binary T-point mask: `Mask2D.from_grid(grid, wet_t)` (which checks the shape against the grid) or `Mask2D.from_mask(wet_t)` derives the wet U, V and X points, the coast classification and the stencil capability with numpy / scipy, and stores them as NumPy arrays (a `pytree_dataclass`, so the mask modules import without JAX); `Mask2D.from_bathymetry(depth, min_depth)` thresholds a depth array first. Read them by point: `mask.wet(at="U")` (`True` = wet), with `kind="strict"` (all four cells wet) and the wall kinds at X; `at=` also takes a field's stagger.
- A function with a mask zeroes its output on the dry points **of its
  output stagger** (`mask.wet()` for T, `mask.wet(at="U")` for U, `mask.wet(at="V")` for V,
  `mask.wet(at="X", kind="strict")` for X). `mask=None` must reproduce the unmasked
  result bit for bit, and an all-ocean mask must equal `mask=None`.
- Masked advection is
  land-safe for every scheme: dry inputs are zeroed with `jnp.where`, every
  upwind-biased scheme falls back to narrower stencils near the coast
  through `upwind_flux` and the tiers of the mask (`mask.tiers`)
  (`Centred(2)` reads only the two cells beside a face), and the fluxes on dry
  faces (`mask.wet(at="U")` / `mask.wet(at="V")` false) are zeroed before the divergence, as in
  `diffuse`.
- Land may hold anything, `NaN` too (e.g. `Mask2D.from_center`): zero the dry
  inputs with `without_dry` (`operators/_utils.py`) before any stencil reads
  them **and** mask the
  outputs with `where`: multiplying by a
  float mask keeps `NaN * 0 = NaN`, and masking only the output still
  leaves a `NaN` gradient at the dry points. The ghost ring is the caller's
  and stays. `tests/test_dry_inputs.py` holds every operation to it.
- Branch on an optional mask with `if mask is not None:`, never `if mask:`
  (a JAX array raises).

### 4. Boundary conditions

- A BC atom (`Dirichlet`, `Constant`, `Neumann`, `Robin`, `Periodic`, `Outflow`, `Extrapolation`, `Reflective`, `Sponge`, `Slip`) is a `pytree_dataclass` in `boundary/atoms.py` that knows neither its face nor its point; it is listed in the `Atom` union there. Its numbers (`value`, `gradient`, `weight`, …) may be arrays `[*batch, N_face]` and are pytree leaves, so they are differentiable.
- `gridax.BC(x=, y=, z=)` (one condition or a `(low, high)` pair) or `west=` / `east=` / `south=` / `north=` / `bottom=` / `top=` says which condition each face has, and `corners="average"` (the default, the mean over the orders of the axes) or `"priority"` (the later axis wins: x over y) what a ghost corner holds. `gridax.fill_ghosts(f, grid, bc, *, mask=None, width=None, stagger=None)` writes the ghost layers of one field: `f` is a `CField`, which has its own point, or a plain array with `stagger="U"` (T by default). The grid gives the spacing (per row on a sphere), in 1-D, 2-D and 3-D; `width` ghost layers are filled, the grid's ring by default. With `mask=` the dry points behind every coast are filled by the same rules (a coast on the east side of the water takes the east face's condition, or that of `BC(coast=BC(…))`). `difference`, `interpolate`, `reconstruct` and `advect` take `bc=` too: they fill as many layers as their scheme reads (`boundary/fill.extend`, private), so a wide stencil keeps its order at the edge. For several fields call `fill_ghosts` once per field. Ghost values are placed so the condition holds **at the wall**, half a cell from the interior point (e.g. Dirichlet: `ghost = 2 * value - interior`).
- Where the field has a node **on** the wall (`U` / `X` on west / east, `V` / `X` on south / north, `W` on bottom / top) the atom writes that node and mirrors it into the layers outside it. A closed basin is `walls = gridax.BC(x=gridax.Dirichlet(0.0), y=gridax.Dirichlet(0.0))`, filled once per velocity component at its own point: `fill_ghosts(u, grid, walls, stagger="U")` and `fill_ghosts(v, grid, walls, stagger="V")`. A `U` field filled at the T-point default leaves `U[:, Nx-2]` open.
- The elliptic wrappers (in sesmax-core, `sesmax_core.gfd`) accept a `gridax.BC` as `bc=` only when all faces are `Dirichlet` (→ DST), zero-valued `Neumann` (→ DCT) or `Periodic` (→ FFT); non-zero Dirichlet values become known values via lifting (`solvers/inhomogeneous.py`, which stays here).

### 5. Solvers

- Rectangular spectral solves come from spectraldiffx; gridax re-exports
  them. Masked domains use the capacitance method, preconditioned CG
  (gaussx's) or multigrid; `docs/solver_comparison.md` says which when.
- Sign convention: the Helmholtz operator `(∇² − λ)` with `λ ≥ 0` is
  negative (semi)definite. A matvec passed to gaussx's CG must be that
  operator; a preconditioner approximates its (negative) inverse.
- Report convergence, don't assume it: `gaussx_linalg.linear_solve_with_info`
  returns `(x, info)` with `info.iterations`, `info.residual_norm` and
  `info.converged`; check `converged` in tests. gaussx solves `(−A) x = −b`,
  so build the operator with `gaussx_linalg.as_linear_operator(matvec,
  in_structure=jax.ShapeDtypeStruct(b.shape, b.dtype), negative_definite=True)`
  and pass the preconditioner as `lambda r: −M(r)`. `gaussx_linalg.CGSolver` raises
  when CG does not converge unless it is built with `throw=False`.
- Randomised construction takes a `key` (`gaussx_linalg.randomized_nystrom`).
- Pre-build what depends only on the geometry (`build_capacitance_solver`,
  `build_multigrid_solver`) and reuse it across right-hand sides.

### 6. Time integration and units

- A step function (from `integrix.march`) is pure and works on any pytree state. The explicit RK
  steps are `step(state, rhs_fn, dt) -> state`; the others take what their
  scheme needs (`rhs_nm1` for `ab2_step`, `state_nm1` for
  `leapfrog_raf_step`, explicit and implicit RHS plus an `implicit_solve`
  for `imex_ssp2_step`) and return the history the next step needs.
- In `integrix.march`, a diffrax solver subclasses `dfx.AbstractERK` with a `ButcherTableau`
  when it is an explicit Runge–Kutta scheme (`RK3SSP`, `SSP_RK104`, …),
  `dfx.AbstractRungeKutta` + `dfx.AbstractImplicitSolver` for IMEX
  (`IMEX_SSP2`), or implements `dfx.AbstractSolver` (`ForwardEulerDfx`). Schemes that do not fit `diffeqsolve` are
  `eqx.Module`s with their own `step` (plus an `init` that bootstraps the
  history for `AB2Solver` and `LeapfrogRAFSolver`; `SplitExplicitRKSolver`
  substeps the fast mode).
- **Operators are unit-agnostic.** Physical constants (the geophysix
  records `SPHERE`, `WGS84`, `STANDARD`) appear only as overridable parameter
  defaults, never inside an expression, in `operators/`, `advection/`,
  `diffusion/` and `solvers/`; rescaling the grid by `L` and the fields by
  their amplitudes must rescale the output by the dimensionally correct
  power and nothing else (no absolute epsilons guarding a ratio).

### 7. JAX numerics

- No Python `if` / `bool()` / `float()` on traced values; a mask or option
  that selects a code path is a concrete Python value or a static field.
- Dtypes follow the input: float32 in gives float32 out even with x64 on.
  A kernel that takes host data calls `check_dtype` on entry, so float64
  with x64 off raises instead of computing in float32; grid metrics take the
  field's dtype (`_metric_like`).
- Divisions and square roots that can hit zero are guarded with
  `jnp.where` on the argument as well as the result
  (a safe speed or a safe denominator), so the gradient stays
  finite too. Spherical divisions by `cos(lat)` go through
  `operators/_utils._safe_div_cos`, which returns `NaN` (not `inf`) at
  pole points, where the metric is degenerate.
- Non-smooth operations on a differentiated path use the smooth surrogates
  (`smooth_abs`, `smooth_max`, `smooth_clamp`).

### The public API

- Export a new public name from `packages/gridax/src/gridax/__init__.py` (import plus an entry in `__all__`, in its logical group), or, for a name that needs JAX, from `packages/gridax/src/gridax/solvers/__init__.py` (its `__all__` is sorted) or `gridax/pipekit/__init__.py`; give it a `::: gridax.Name` (or `::: gridax.solvers.Name`) entry on its page in `docs/api/` (`tests/test_public_names.py` checks it), and run `uv run poe capabilities`.
- Google-style docstrings (`Args:`, `Returns:`, `Raises:`, `Examples:`, with no types, which the signature gives): the one-line summary, then the defining formula in Unicode half-index notation, then the sections; each argument says its symbol. Every public name has an `Examples:` section that builds its own small data and shows shapes, booleans or exact values. `packages/gridax/tests/test_docstring_examples.py` runs every example as a doctest, skipping one that needs an extra that is not installed. Every private function and class, and every private method that does not override a hook a base class documents (`_apply`, `_ghost`, `_ladder`, …), has at least a one-line docstring saying what it does, so the next contributor finds it and reuses it instead of writing it again; it needs no `Examples:`. Closures nested in a function are exempt. `packages/gridax/tests/test_private_docstrings.py` checks it.

## Python

Type hints on every public function, Google-style docstrings,
a `pytree_dataclass` in gridax's operators and an `eqx.Module` in `gridax.solvers` and `gridax.pipekit` (never a plain dataclass) for anything that holds arrays, and
`from __future__ import annotations` in new modules.
