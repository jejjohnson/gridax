---
name: add-time-integrator
description: Where a time-integration scheme for a gridax model goes — generic steppers (explicit RK, multistep, IMEX, split-explicit, semi-Lagrangian) and their diffrax solvers live in integrix, not here. Use when asked to add, port or implement a time stepper, Runge–Kutta scheme, multistep / leapfrog scheme, IMEX or split-explicit integrator in gridax.
---

# Add a time integrator

gridax holds no stepper and keeps no alias for one: they moved to `integrix.march`, with their diffrax solvers and their convergence tests. Add a new scheme there, with integrix's own `add-stepper` skill, and search its `docs/api/capabilities.md` first. A generic ODE scheme that diffrax already ships (`dfx.Tsit5`, `dfx.Kvaerno5`) needs no wrapper.

What can change here is the part tied to the C-grid: the right-hand side a stepper calls, such as `gridax.t_point_coordinates` for the nodes of `integrix.march.semi_lagrangian_step`. That is a stencil operator: follow `add-stencil-operator`. Then update `docs/time_integration.md` and `docs/time_integration_usage.md`, which say how gridax operators and `integrix.march` go together.
---
name: add-time-integrator
description: Where a time-integration scheme for a gridax model goes — generic steppers (explicit RK, multistep, IMEX, split-explicit, semi-Lagrangian) and their diffrax solvers live in integrix, not here. Use when asked to add, port or implement a time stepper, Runge–Kutta scheme, multistep / leapfrog scheme, IMEX or split-explicit integrator in gridax.
---

# Add a time integrator

gridax holds no stepper and keeps no alias for one: they moved to `integrix.march`, with their diffrax solvers and their convergence tests. Add a new scheme there, with integrix's own `add-stepper` skill, and search its `docs/api/capabilities.md` first. A generic ODE scheme that diffrax already ships (`dfx.Tsit5`, `dfx.Kvaerno5`) needs no wrapper.

What can change here is the part tied to the C-grid: the right-hand side a stepper calls, such as `gridax.t_point_coordinates` for the nodes of `integrix.march.semi_lagrangian_step`. That is a stencil operator: follow `add-stencil-operator`. Then update `docs/time_integration.md` and `docs/time_integration_usage.md`, which say how gridax operators and `integrix.march` go together.
