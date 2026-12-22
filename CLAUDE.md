# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Grid first.** Before touching an operator, re-read contract 1 in
  `AGENTS.md` (same-index staggering and which ghost cells each direction
  reads): most stencil bugs here are an off-by-one-half in the slice.
- **Subagents** (`.claude/agents/`), both read-only, both used by
  `finitevolx-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/capabilities.md` (gridax, spectraldiffx, gaussx) or a shared
    private helper?
  - `grid-numerics-reviewer`: stagger and half-index slices, unfilled
    ghost cells, write regions, mask and `NaN` semantics, conservation,
    units, the sphere, CFL and solver signs, dtypes, traced control flow.
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
