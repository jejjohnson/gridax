---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

Two tools build one site (`docs/README.md` has the details): mystmd builds the theory pages, usage guides, research notes and notebooks from `docs/myst.yml`, and Zensical + mkdocstrings (Google docstring style) builds the API reference from `mkdocs.yml` into `/reference/`. `scripts/build_docs.py` (`uv run poe docs`) builds both, assembles them into `public/` and fails on any broken link; `docs.yml` runs it on every pull request, and `pages.yml` deploys on every push to `main`. Each topic has a theory page in the MyST `toc` and an API page in the Zensical nav:

| Topic | Theory / usage | API |
|---|---|---|
| Grid, staggering, ghost cells | `docs/cgrid_discretization.md` | `docs/api/grids.md` |
| Masks | `docs/masks.md` | `docs/api/masks.md` |
| Located fields | `docs/fields.md` | `docs/api/fields.md` |
| Schemes | `docs/schemes.md` | `docs/api/schemes.md` |
| Multilayer vs 3-D | `docs/multilayer_vs_3d.md` | |
| Raw stencils, the derivative stack | `docs/stencils.md` | `docs/api/stencils.md` |
| Difference / interpolation | `docs/difference.md`, `docs/interpolation.md` | `docs/api/difference.md`, `docs/api/interpolation.md` |
| Advection and reconstruction | `docs/advection.md` | `docs/api/advection.md`, `docs/api/reconstruction.md` |
| Boundary conditions | `docs/boundary_conditions.md` | `docs/api/boundary_conditions.md` |
| Divergence, vorticity, diffusion, Coriolis, momentum, diagnostics | `docs/spatial_operators.md` | `docs/api/{divergence,vorticity,diffusion,coriolis,momentum,diagnostics}.md` |
| Time integration | `docs/time_integration.md`, `docs/time_integration_usage.md` | `docs/api/time_integration.md` |
| Elliptic solvers | `docs/elliptic_solvers.md`, `docs/elliptic_solvers_usage.md`, `docs/solver_comparison.md` | `docs/api/{elliptic,spectral_solvers,spectral_transforms,capacitance,iterative}.md` |
| Multigrid | `docs/multigrid_solver.md`, `docs/multigrid_solver_usage.md` | `docs/api/multigrid.md` |
| pipekit operators (Tier B) | `docs/notebooks/pipekit_composition.py` | `docs/api/pipekit.md` |
| Every public name | `docs/capabilities.md` (generated) | |

Writing style:

- Google-style docstrings for every public function and class, with maths in the notation of the GeoStack `style-math` skill written in Unicode (`Δx`, `i+½`, `∂`, `∑`, `ᵀ`; subscripts as `δₓ` or `δ_y`, never `ᵧ`, which is a gamma).
- Be pedantic and pedagogical: every stencil carries a comment above it with its half-index formula in Unicode (`# δₓh[j, i+½] = (h[j, i+1] - h[j, i]) / Δx`; comments keep the ASCII minus, since ruff's RUF003 flags `−`), and array shapes are tracked in comments (`[Ny, Nx]`). Comments sit above the line they explain, never beside it, except `# noqa` and `# ty: ignore` pragmas.
- Theory pages are MyST: maths in `$…$` and `$$…$$` is rendered by KaTeX (write `1/2`, not `½`, inside maths), admonitions are `:::{note}` (MkDocs' `!!!` renders as plain text), and a link to a section uses an explicit `(label)=` above its heading.
- Link from prose to an API object with `[name](xref:api#gridax.Name)` (or `xref:api#gridax.solvers.Name`) and to an API page by its deployed URL (`https://jejjohnson.github.io/gridax/reference/masks/`). A relative link into `docs/api/` publishes the Markdown source as a download, and the build fails on it.

Example notebooks live in `docs/notebooks/` as **jupytext percent-format `.py` files**. mystmd cannot read them, so `scripts/build_docs.py` writes an unexecuted `.ipynb` beside each one (gitignored) and mystmd renders that, so the rendered page shows no cell outputs. Figures are saved by the notebook itself (`matplotlib.use("Agg")`, `fig.savefig(IMG_DIR / "name.png")` into `docs/images/<notebook>/`) and embedded from a markdown cell (`![...](../images/<notebook>/name.png)`, relative to the notebook file); regenerate them by running the script (`uv run python docs/notebooks/<name>.py`) and commit the PNGs. Add each notebook to the `toc` of `docs/myst.yml` under the part and chapter it covers in `docs/tutorials.md`, as `notebooks/<name>.ipynb`, and link to it from prose as `notebooks/<name>.ipynb` too. The
double-gyre models in `scripts/` write their GIFs and Zarr stores to
`--output-dir`; `docs/examples.md` shows the committed GIFs.

Research and design notes (boundary-condition design, gap analyses) live in `docs/design/` and are listed under "Research notes" in the `toc`.
