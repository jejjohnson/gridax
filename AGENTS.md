# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

gridax is finite-volume operators on staggered Arakawa C-grids in JAX:
grids and land / ocean masks, raw stencils, difference / interpolation /
advection / diffusion operators, boundary conditions, diagnostics,
elliptic and multigrid solvers, and time integrators built on
diffrax, for 1-D, 2-D, 3-D and multilayer ocean and atmosphere models.
Everything is a pytree (a `pytree_dataclass` in gridax's operators, an `eqx.Module` in `gridax.solvers` and `gridax.pipekit`) or a pure function, so it runs under `jit`, `vmap` and `grad`;
the operators also run on NumPy. Ocean models are built on it, so **gridax is a
library of primitives**: new code composes what is here, and anything
genuinely new lands where the next person will find it.

The repository is a uv workspace with one package, `packages/gridax/` (`src/gridax/`, import `gridax`; this library was called finitevolX, then gridax-jax on gridax, and #477 folded the two into one). The base install holds the grids, masks, stencils and operators and runs on NumPy alone: it depends on NumPy, SciPy, jaxtyping, geophysix and pipekit-array (for `pipekit_array.arrays` and the adapter of `CField`), never on JAX or Equinox, and CI installs it alone to check that (`gridax-numpy-only` in `ci.yml`). `gridax.solvers` needs the `jax` extra (`pip install "gridax[jax]"`: jax, equinox, lineax, gaussx, spectraldiffx) and `gridax.pipekit` the `pipekit` extra (`pip install "gridax[pipekit]"`: pipekit-jax, integrix); `import gridax` imports neither, and `tests/test_import_isolation.py` checks it. The root project is `gridax-workspace`, the unpublished development environment (`Private :: Do Not Upload`): it installs `gridax[jax,pipekit]` with the test, dev, docs and example dependencies and holds the tool config. Everything under `gridax/_src/` is private. The public API is `gridax.__all__` (from `gridax/__init__.py`; its order is a logical grouping, not alphabetical: ruff's `RUF022` is off) with the `gridax.stencils`, `gridax.schemes`, `gridax.advection` and `gridax.analysis` namespaces, `gridax.solvers.__all__` (sorted) and `gridax.pipekit.__all__`.

The module map is in [`.claude/rules/code.md`](.claude/rules/code.md).

The four layers of the derivative stack are the ones `docs/stencils.md` ("The derivative stack") and `docs/masks.md` describe: Layer 0 coefficients (numbers, no arrays), Layer 1 raw stencils, Layer 2 canonical functions (one per operation, `grid` positional, `mask=` keyword; `gridax.analysis` is its collocated part on bare arrays), Layer 3 the binding (`GridOps` holds a grid and a mask, and each method is one call of a Layer 2 function). ADR 1 has the reasons and the rejected alternatives.

`scripts/` holds example models (`swm_linear.py`, `shallow_water.py`,
`qg_1p5_layer.py`, smoke-tested by `tests/test_scripts.py`) and the docs
figure generator (`generate_solver_figures.py`); `scripts/capabilities.py`
builds the capability index.

### Boundaries

- **Backends.** Everything in `gridax` is written against the array API, so it runs on NumPy, JAX, CuPy or anything `array-api-compat` knows, and must import without JAX (the `gridax-numpy-only` CI job and `tests/test_numpy_parity.py` check it). A function takes `xp = namespace_of(<its array arguments>)` (`pipekit_array.arrays`, shared with geophysix and radiomax; NumPy values join the other library) and calls `xp.*`, never `jnp.*`. The few operations the standard lacks go through `pipekit_array.arrays`: `set_at` (for `.at[...].set`), `pad`, `vmap` (for `eqx.filter_vmap` over levels), `optimization_barrier` and `stop_gradient`. On JAX inputs each hook calls JAX's own primitive, so jitted code lowers as if written in `jax.numpy`. Code that needs JAX itself (the solvers, the integrix glue, the pipekit layer) belongs in `gridax.solvers` or `gridax.pipekit`, behind their extras, and nothing outside them imports it. gridax never imports sesmax.
- **Upstream: spectraldiffx and gaussx**, both pinned to a release tag in
  `[tool.uv.sources]` plus a `>=` floor in `dependencies` (neither is on
  PyPI; from gaussx gridax declares `gaussx-linalg` only). spectraldiffx owns the spectral transforms, the rectangular
  Poisson / Helmholtz solvers, their eigenvalues and the capacitance solver;
  gridax re-exports 78 of its names unchanged. gaussx owns structured
  linear algebra, CG included (`gaussx_linalg.linear_solve_with_info` with
  `gaussx_linalg.CGSolver`, `gaussx_linalg.NystromPreconditioner`); gridax re-exports
  its tridiagonal solves, and `MultigridSolver.as_preconditioner()` hands its
  levels to `gaussx_linalg.MultigridPreconditioner`. Use their public APIs only;
  neither imports gridax.
- **Downstream**: ocean models (e.g. somax) build on the operators and
  rebuild them in nondimensional units, which is why operators must stay
  unit-agnostic (contract 6, `tests/test_scale_covariance.py`).
- **Pure `jnp` slicing.** Stencils are written with array slices; do not
  depend on `finitediffx` or `kernex`.
- **NumPy / SciPy only at construction time**, on concrete values: mask
  construction (`Mask2D.from_mask`, `scipy.ndimage`), multigrid level
  building. Never on a traced value.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `packages/*/src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Module map, What gridax is built on, Reuse before you write, The contracts, Python |
| `tests/**`, `packages/*/tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

## Reuse before you write

Before writing a stencil, an operator, a BC, a solver or a helper, find out
whether it exists:

1. **Search the capability index.** [`docs/capabilities.md`](docs/capabilities.md) lists every name in the `__all__` of `gridax`, its `stencils` / `advection` / `analysis` namespaces, `gridax.solvers` and `gridax.pipekit`, grouped by the module that defines it (re-exports grouped by library), with a one-line summary; then the public API of spectraldiffx, gaussx and integrix.march. It is generated (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`.
2. **Read the theory page for the area** (see "Documentation" below): most
   operator families document the stencil, the ghost cells they read and the
   mask semantics there.
3. **If it is missing, add it at its layer**, in the subpackage that owns the
   concept: a raw index pattern in `operators/stencils.py`, a canonical
   function next to its family. A helper two
   modules need goes into the owning module (or `operators/_ghost.py`,
   `operators/_utils.py`), not inline in one caller.
4. **One object, one name.** A gridax name never means something
   different from the same name in spectraldiffx or gaussx; the deliberate
   exceptions are listed with their reason in `ALLOWED_SHARED_NAMES` in
   `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

Downstream users get gridax's guidance through the Claude Code plugin
in `plugins/finitevolx/` (published by `.claude-plugin/marketplace.json`)
and `docs/llms.txt` (`scripts/build_docs.py` copies it to the site root); see
`docs/agents.md`. When the public API or the headline usage changes, update
`plugins/finitevolx/skills/finite-volume-models-with-finitevolx/` too:
`tests/test_plugin_skill.py` runs its worked example and checks that every `fvx.X` / `gs.X` / `gridax.X` / `gridax.solvers.X` it and the plugin reviewer name still exists.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`,
`ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install              # uv sync --all-extras + pre-commit hooks
uv run poe test                 # the unit tier, on two workers (no coverage)
uv run poe test-docs            # the tests that read a README, a page or a notebook
uv run poe test-extended        # the slow and integration tests (CI runs them after the merge)
uv run poe test-all             # every tier but the proofs
uv run poe test-proofs          # the Lean proofs in tests/proofs (needs elan)
uv run poe lint                 # ruff check .
uv run poe format               # ruff format . && ruff check --fix .
uv run poe typecheck            # uv run ty check packages/gridax/src
uv run poe check                # lint, format check, ty, and the unit and docs tests
uv run poe capabilities         # regenerate docs/capabilities.md
uv run poe docs                 # build the docs site into public/ and check every link
uv run poe docs-serve           # build, then serve the docs at http://127.0.0.1:8000
uv run poe precommit            # every pre-commit hook on every file
```

Run one test from the repo root (the `tests` package imports
`tests.fixtures`): `uv run pytest tests/test_difference.py -k T_to_U -v`.
Use `-n 2` (pytest-xdist, in the `test` extra), not `-n auto`: a worker
peaks at ~2 GB RSS, and more workers get OOM-killed on 8 GB machines and on
the hosted runners (they show up as "worker 'gwN' crashed").

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test-all` (or `uv run pytest tests -n 2`): zero failures. While
   iterating, `uv run poe test` (the unit tier) plus the slow tests of the files you
   touched is enough; run every tier before pushing.
2. `uv run ruff check .`: the **entire** repo, including `tests/` and
   `scripts/` (CI runs `ruff check .`; a subdirectory misses their import
   sorting). `docs/` and `notebooks/` are excluded by the ruff config.
3. `uv run ruff format --check .`
4. `uv run ty check packages/gridax/src` (`uv run poe typecheck`): no errors.
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing an operator's math on purpose: regenerate the goldens
   (`uv run python tests/fixtures/_gen_golden.py`) and explain the diff in
   the PR.
7. After changing a dependency: `uv lock`, and commit `uv.lock`.
8. After changing docs or docstrings: `uv run poe docs` (needs mystmd: `npm install -g mystmd`). It fails on MyST errors and any broken link, and lists MyST warnings without failing, so read its log for new ones; the `Docs` workflow runs it on every pull request.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- Never push to or merge into `main` / `master` unless explicitly told to
  ("push to main", "merge to main"). Never run `git push` unless asked;
  commit locally on a feature branch. "Merge the branch" means push the
  feature branch, not merge into `main`. Confirm before anything that
  affects a shared branch.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/)
  (`<type>[optional scope]: <description>`) with a lowercase subject
  (`feat(advection): add …`); CI validates PR titles. Types: `feat`, `fix`,
  `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`,
  `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- Releases are cut by release-please; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** Read it
  first and treat it as the base; only append checklist items or update
  their status. (An agent making a small follow-up change must not replace
  the description with one scoped to its own work.)
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never
committed); track work in GitHub issues.
