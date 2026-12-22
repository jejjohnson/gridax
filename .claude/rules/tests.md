---
paths:
  - "tests/**"
  - "packages/*/tests/**"
  - "lean/**"
---

# Tests

## What enforces them

Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_scale_covariance.py` | Operators are unit-agnostic (length and amplitude rescaling, masked and unmasked, Cartesian and spherical); `TestConstantsAudit` fails on a physical constant used outside a parameter default; `TestReconstructionAmplitudeCovariance` holds every WENO / TVD case to rounding at field amplitudes 1e-9 to 1e3 (relative epsilons) |
| `tests/test_*_masks.py` + `tests/fixtures/` | Golden-output regression for every mask-aware operator: unmasked and masked outputs match the committed `tests/fixtures/golden/*.npz`, all-ocean equals unmasked, dry points are exactly zero |
| `tests/test_fixture_smoke.py` | The golden-fixture inputs, masks and helpers themselves |
| `tests/test_convergence.py` | Second-order spatial convergence of the difference operators |
| `tests/test_jax_transforms.py`, `tests/test_differentiable.py` | `jit` / `vmap` match eager execution; the smooth surrogates differentiate |
| `tests/test_registry_parity.py` | Every canonical function is implemented on exactly the grid types `SUPPORT` lists, and raises `NotImplementedError` naming the others |
| `tests/test_gridops.py` | `GridOps` has a method per canonical function defined on its grid, equal to it bit for bit, eager and jitted with the binding as an argument |
| `tests/test_moves.py` | `difference` and `interpolate` are exact on the coordinates for every move and C-grid |
| `tests/test_located.py` | Every canonical function declares the points of its operands and result (`@located`), its `CField` path gives the array path's data exactly, and an operand on another point raises |
| `tests/test_calculus.py` | The vector calculus: exact on linear fields, discrete identities (∇·∇⊥ψ = 0, ∇×∇f = 0, summation by parts) |
| `tests/test_dry_inputs.py` | No operation with a mask reads a dry value: the result and the gradient do not change with what land holds, and without land nothing changes |
| `tests/test_batch_dims.py` | Every 2-D entry point annotated `*batch Ny Nx` equals a loop over the batch members, masked and unmasked, eager and under `jit` |
| `tests/test_dtype_behavior.py` | float32 and float64 agree; outputs are finite on extreme inputs |
| `tests/test_open_walls.py`, conservation tests in `test_advection.py`, `test_jacobian.py`, `test_momentum.py`, `test_diagnostics.py` | Mass / energy / enstrophy conservation of the flux-form and Arakawa schemes, including `wall="open"` |
| `tests/proofs/` (tier `proof`) | Lean proofs, by [noether](https://github.com/pmocz/noether): the limiter bounds at every array size; on a few cells, the identities of the difference operators (also around an island and on the sphere), what advection, diffusion, the viscous stress, the vortex force and the Coriolis force conserve or dissipate, the symmetry of the solvers' operators, what the interpolations and ghost fills are exact for, and the bounds of WENO3, upwind and Rusanov face values |
| `tests/test_stencils.py`, `tests/test_ghost.py`, `tests/test_grid.py`, `tests/test_cgrid_mask.py` | Raw stencil slices, the ghost-ring helpers, grid and mask construction |
| `tests/test_stencil_lowering.py` | The performance rewrites equal their composed forms, and their VJPs have one `pad` per distinct offset (a JAX-level check, no timing) |
| `tests/test_elliptic*.py`, `tests/test_multigrid.py`, `tests/test_inhomogeneous.py`, `tests/test_solver_deprecations.py` | Solvers against analytic solutions, preconditioner benefit, known-value lifting, that the moved and removed names raise `AttributeError` |
| `tests/test_timestepping*.py`, `tests/test_diffrax_solvers.py` | Convergence order and accuracy of the `integrix.march` step functions and diffrax solvers as gridax's tests use them; the pure steps match their diffrax twins (`TestPureFunctionalVsDiffrax`) |
| `tests/test_scripts.py` | The example models in `scripts/` run stably on small grids |
| `tests/test_public_names.py` | Every public function and class has an API page, and the type hints of every public function resolve |
| `packages/gridax/tests/test_docstring_examples.py` | Every `Examples:` section in gridax's docstrings runs as written (a docstring whose example needs an absent extra is skipped) |
| `packages/gridax/tests/test_private_docstrings.py` | Every private function, class and method in gridax has a docstring, except a method that overrides a hook its base class documents |
| `tests/test_capabilities.py` | `docs/capabilities.md` is current; no name shadows a spectraldiffx / gaussx name with a different object |
| `tests/test_plugin_skill.py` | The downstream plugin's worked example runs and its stated results hold; every `fvx.X` (`gridax`), `gs.X` (`gridax.solvers`) and `gridax.X` / `gridax.solvers.X` the plugin names exists |
| `pyproject.toml` `filterwarnings = ["error", ...]`, `xfail_strict = true` | Any warning other than a `DeprecationWarning` fails a test; an `xfail` that starts passing fails too |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md). Markers are registered in `pyproject.toml` with `--strict-markers`, and `tests/conftest.py` rejects a test marked both `slow` and `integration`.

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (convergence sweeps, large grids, gradients of high-order schemes, solver builds). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(64, marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow (the `scripts/` models, the plugin's worked example, full time integrations), or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository. None here yet.
- **`proof`:** a claim in `tests/proofs/`, proved in Lean. The folder's `conftest.py` sets the marker. See "Proofs" below.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Pull request that changes the source, `tests/proofs/`, `lean/` or the dependencies | the proofs whose statement changed (see "Proofs") |
| Pull request with the `ci:proof` label | every proof |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on Python 3.12 and 3.13, on Ubuntu and macOS; the proofs on 3.12 and Ubuntu only |

`environments.yml` runs gridax's tests without JAX installed. PRs are tested whatever their base branch, so stacked PRs get CI too. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

- One test class per operator and dimension, with pytest fixtures for the
  grids; analytic checks (constant → 0, linear → constant, convergence
  order, conservation) plus golden outputs for mask-aware operators.
- `tests/conftest.py` enables x64 for the whole session, so every test runs
  in float64 regardless of collection order or xdist worker; do **not**
  call `jax.config.update("jax_enable_x64", ...)` in a test module. A test
  about float32 behaviour builds float32 inputs explicitly (dtypes follow
  the input). Standalone scripts and notebooks still enable x64 themselves.
- `filterwarnings = "error"`: fix a warning rather than silencing it, or
  filter it in the one test that expects it.

### Proofs

A proof holds for every value of the arrays, where a test holds for the ones it tries. It treats numbers as exact, so it says nothing about rounding: keep the numerical test of the same property.

- A limiter works on each entry alone, so its bounds are proved at every array size. The operators plan their slices from the grid's length, so `claim` in `tests/proofs/_cells.py` replays them on one small grid, and the claim holds at that size only: give the size in the module's docstring.
- State the walls. The total changes only by what crosses them, so a claim that it stays needs shut walls or a periodic domain.
- Beside each group of claims, put one that is false and must fail (`false=True`, `expect_fail=`). It passes whenever Lean cannot prove it, so check with numbers that it is false. Leave it one or two free numbers: Lean tries everything before it gives up, which costs a minute on a whole grid of them.
- On a pull request, CI traces every claim before and after the change and compares the Lean statements, which takes seconds and no Lean. It proves only the claims whose statement, hand proof or expected outcome changed. So a change to a shared helper reaches every claim above it, and a refactoring that computes the same reaches none. `uv run poe test-proofs --since origin/main` does the same locally.
- `uv run poe test-proofs` needs [elan](https://lean-lang.org/install/) and about 12 GB; the first run downloads Lean's library in about 3 minutes.
- When Lean cannot finish a proof alone, noether writes a stub to `lean/Noether/Proofs/`: finish it there and commit it. Its `stmt-hash` ties it to the statement, so a change to the operator (or a new noether version) that changes the statement fails the proof as stale. Run the proofs again, copy the new statement and hash over, and repair the proof. Delete the stub of a claim that turned out false.

### Tests that assert on random draws

- Randomness here is incidental (random input fields, Nyström probes): pin
  it with `jax.random.PRNGKey(n)` or `np.random.default_rng(n)` in the test.
- A tolerance tuned on one draw must hold for a few other seeds; say in a
  comment where a non-obvious tolerance comes from (truncation order, solver
  `rtol`, float32 epsilon).
