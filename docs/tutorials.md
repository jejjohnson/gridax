---
title: Boxes, triangles and waves
subtitle: "Three ways to put a sea in a computer, with gridax, meshax and spectraldiffx: 39 notebooks in seven parts"
short_title: Boxes, triangles and waves
description: "The contents of the discretisation tutorials for gridax, meshax and spectraldiffx: 39 notebooks in 12 chapters and seven parts, on boxes, triangles and waves, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

The sea is smooth and a computer holds a list of numbers, so something has to be thrown away. You can cut the water into boxes and keep the average of each one. You can cut it into triangles that follow the coast. Or you can describe the whole sea as a sum of waves and keep how high each one is. This series takes the same few problems (carry it, mix it, find the flow from its spin) and solves them all three ways, so that at the end you can choose. It uses [gridax](https://jejjohnson.github.io/gridax/) for the boxes, [meshax](https://jejjohnson.github.io/meshax/) for the triangles and [spectraldiffx](https://jejjohnson.github.io/spectraldiffx/) for the waves. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 24 notebooks with a ★ are the core path, which goes from one box to a comparison of all three methods around an island. It needs no code that we don't have. If you already use a grid and wonder about triangles, read [Part I](#btw-part-1), then [Part III](#btw-part-3), and then [Part VII](#btw-part-7).

**Two series, one sea.** This one asks *how do I put a sea in a computer?* Its twin, [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/), asks *which sea do I put in?*: waves, rotation, wind, layers, and what a model leaves out. They can be read in either order. The twin does all its work on uniform boxes, and sends you here when you want to change them.

**Who does what.** gridax says where each number lives in a box and what flows through its walls. meshax does the same for triangles, and keeps the list of who touches whom. spectraldiffx turns a field into waves and back. [integrix](https://jejjohnson.github.io/integrix/) takes the steps in time and [gaussx](https://jejjohnson.github.io/gaussx/) solves the large linear systems. Each chapter has an *Under the hood* paragraph that says who does what in that chapter.

**What the letters mean.** [One table](#btw-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Three tags.** Every notebook has a *scenario*, which is what we simulate, and a *method*, which is how the sea is cut up. A scenario has a *domain*, the shape of its sea, and the domain is what decides which methods fit. [The next sections](#btw-methods) list all three.

**Status.** *New* means the notebook has not been written. *Rework* means that a page in one of our docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#btw-build-list) says what is missing. Under *Where it breaks*, the numbers in chapters 2, 3, 6, 7 and 9 were measured on a small version of the scenario, and those in chapter 5 are from the docs of meshax. The other chapters say it in words.

(btw-levels-roles)=
## Levels and roles

The whole series is one sentence: **decide what your numbers stand for (box averages, corner values or wave heights), then move, mix and solve with them, and compare the methods at equal cost.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what chapter 1 and the real coasts of chapter 12 do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [2](#btw-ch2), [4](#btw-ch4) to [6](#btw-ch6) | boxes, triangles, waves |
| verb | what is done? | [3](#btw-ch3), [7](#btw-ch7) to [11](#btw-ch11) | take a slope, move, mix, solve, compare |
| sentence | what does the whole thing do? | [1](#btw-ch1), [12](#btw-ch12) | your own coast, from a shoreline to a choice |

The nouns and the verbs form a table. The three nouns are Parts II to IV, and the verbs of Parts V and VI are then done once for each noun: an ash cloud moves through the walls of a box in [chapter 7](#btw-ch7) and through the edges of a triangle in [chapter 8](#btw-ch8). The adverbs sit inside those chapters, because upwind, WENO and conjugate gradients are ways of doing the same thing.

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [2.2](#btw-ch2) is an adjective (staggered), but what you call is `CartesianCGrid2D`, the grid that has the property. A name with a dot belongs to the library in front of it.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a grid, a mask or a mesh | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒) or sets several methods side by side. Where a notebook uses several objects, the column gives the one that carries its idea.

(btw-contents)=
## Contents

The brackets hold the [scenario](#btw-scenarios) and the [method](#btw-methods).

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Boxes, triangles and waves (39)        ★ = core path, ⚒ = needs new code
                              ├── I · One equation, three ways to write it down (3): what does a computer keep of a smooth sea?
L1    sentence                │   └── 1  The same sea three times
L2  ○ noun         primitive  │       ├── ★ 1.1  A sea becomes a list of numbers: box averages, corner values, wave heights  [island sea · all three]
L2  ○ adverb                  │       ├── ★ 1.2  One warm patch, carried three ways  [warm eddy · all three]
L2  ○ verb                    │       └── ★ 1.3  How wrong is it, and how fast does it get better? Error, order, and a made-up answer to check against  [warm eddy · all three]
                              ├── II · Boxes (6): where does each number live?
L2    noun                    │   ├── 2  Boxes and walls
L3  ○ noun         structure  │   │   ├── ★ 2.1  What comes in, minus what goes out: the budget of one box  [river plume · boxes]
L3  ◐ adjective    structure  │   │   ├── ★ 2.2  Why the current sits on the walls: staggering, and the pattern a plain grid can't see  [lake · boxes]
L3  ◐ noun         structure  │   │   ├── ★ 2.3  Land, sea and the line between: one mask and a ring of ghost boxes  [island sea · boxes]
L3  ○ adjective    structure  │   │   └──   2.4  Round planets, uneven boxes: spheres, stretched levels, layers  [globe · stretched boxes]
L2    verb                    │   └── 3  Reading the neighbours
L3  ◐ verb         primitive  │       ├── ★ 3.1  A slope from a few boxes: weights, order, and waves that run slow on a grid  [ocean swell · boxes]
L3  ○ verb         primitive  │       └── ★ 3.2  Spin and squeeze: vorticity, divergence, and sums that cancel to the last digit  [ocean eddies · boxes]
                              ├── III · Triangles (7): what if the boxes followed the coast?
L2    noun                    │   ├── 4  From a coast to a mesh
L3  ◐ noun         strategy   │   │   ├── ★ 4.1  A coast is not a staircase: points that crowd at the shore, and the triangles between them  [island sea · triangles]
L3  ◐ verb         primitive  │   │   ├── ★ 4.2  Cut out the land: puddles, pinched corners, and a name for every open edge  [river plume · triangles]
L3  ○ adjective    primitive  │   │   └── ★ 4.3  Is this mesh any good? Thin triangles, small ones, and the step they force  [island sea · triangles]
L2    noun                    │   └── 5  What touches what
L3  ○ noun         structure  │       ├── ★ 5.1  Who shares this edge, and which way does it point? The budget of one triangle  [river plume · triangles]
L3  ○ noun         strategy   │       ├── ★ 5.2  Corner or middle? Two homes for a field, and the cell each one owns  [island sea · triangles]
L3  ○ adverb       strategy   │       ├──   5.3  A slope with no rows or columns: two recipes, and where each goes wrong  [temperature front · triangles]
L3  ○ noun         setup      │       └──   5.4  No poles, no seams: a globe made of triangles  [globe · triangles]
                              ├── IV · Waves (3): what if every number covers the whole domain?
L2    noun                    │   └── 6  Spectral methods
L3  ◐ verb         structure  │       ├── ★ 6.1  A slope is a multiplication: Fourier, and the false waves a product makes  [solitons inside the sea · waves]
L3  ○ noun         structure  │       ├──   6.2  Crowd the points at the wall: Chebyshev  [wind on the sea surface · waves]
L3  ○ noun                    │       └──   6.3  All the way round, poles included: spherical harmonics  ⚒  [planetary waves · waves]
                              ├── V · Move it, mix it (6): what carries a thing from cell to cell?
L2    verb                    │   ├── 7  Through the walls of a box
L3  ◐ adverb       strategy   │   │   ├── ★ 7.1  Smear or wiggle: the choice every transport scheme makes  [ash cloud · boxes]
L3  ◐ adverb       strategy   │   │   ├── ★ 7.2  Sharp edges that stay sharp: limiters and WENO, in two dimensions  [ash cloud · boxes]
L3  ◐ adjective    primitive  │   │   ├──   7.3  Up against the coast, and up through the water: narrower stencils, vertical fluxes  [river plume · boxes]
L3  ◐ verb         primitive  │   │   └── ★ 7.4  Smooth only what the grid can't hold: diffusion, fourth-order diffusion, stress  [temperature front · boxes]
L2    verb                    │   └── 8  Through the edges of a triangle
L3  ◐ adverb       strategy   │       ├── ★ 8.1  Upwind when there is no row: MUSCL, and limiters that look all the way round  [island sea · triangles]
L3  ○ verb         primitive  │       └──   8.2  Mixing across crooked edges: when two neighbours are enough, and when they lie  [temperature front · triangles]
                              ├── VI · The answer everyone must agree on (7): what if one cell depends on all of them?
L2    verb                    │   ├── 9  Elliptic solves on boxes
L3  ◐ verb         strategy   │   │   ├── ★ 9.1  One eddy is felt everywhere: from spin to flow, and how far the pull reaches  [ocean eddies · boxes]
L3  ◐ adverb       strategy   │   │   ├── ★ 9.2  Turn a solve into a division: sines, cosines, and the wall each one fits  [double gyre · boxes]
L3  ◐ adverb       setup      │   │   ├── ★ 9.3  A coastline breaks the trick, and a small matrix mends it: capacitance  [island sea · boxes]
L3  ◐ adverb       setup      │   │   ├──   9.4  Or guess and improve: conjugate gradients and multigrid, with the easy solve as a helper  [island sea · boxes]
L3  ◐ adjective    strategy   │   │   └──   9.5  Water you can't squeeze: the pressure that keeps it so, and flow through a strait  [strait · boxes]
L2    verb                    │   └── 10 Elliptic solves on triangles
L3  ◐ noun         primitive  │       ├── ★ 10.1 The coast comes for free: the cotangent Laplacian, and the finite elements hiding in it  [island sea · triangles]
L3  ◐ adverb       strategy   │       └──   10.2 Factor once or guess every time: two solvers, and a gradient for the price of one more solve  [island sea · triangles]
                              └── VII · Which one? (7): how do you choose, and how do you defend it?
L2    verb                        ├── 11 Side by side
L3  ○ verb         primitive      │   ├── ★ 11.1 An eddy meets an island, three times: staircase, triangles, mended waves, and error against cost  [island sea · all three]
L3  ○ verb                        │   ├──   11.2 Fine here, coarse there: what the smallest cell costs everybody else  [strait · stretched boxes, triangles]
L3  ○ verb         primitive      │   ├── ★ 11.3 A field or a cloud of particles? The same release, carried both ways  [ash cloud · boxes, particles]
L3  ○ verb         primitive      │   ├──   11.4 Does the gradient survive? Limiters, solves and masks under a backward run  [ash cloud · boxes, triangles]
L3  ○ verb                        │   └──   11.5 From boxes to triangles and back, without losing a gram  ⚒  [river plume · boxes, triangles]
L1    sentence                    └── 12 On a real coast
L1  ○ sentence     primitive          ├──   12.1 Your own coast: from a shoreline to a choice you would defend  [Mediterranean 📍 · boxes, triangles]
L1  ○ sentence                        └──   12.2 A tsunami on triangles: one mesh from the open ocean to the harbour  ⚒  [tsunami · triangles]
```

(btw-methods)=
## The methods

| Method | What it keeps | Rows and columns? | All the same size? | Library |
| --- | --- | --- | --- | --- |
| Uniform boxes | the average of each box | yes | yes | gridax |
| Stretched boxes | the average of each box | yes | no, but a thin column is thin from top to bottom | gridax |
| Triangles | the average around each corner, or in each triangle | no, so the neighbours are a list | no, and small ones can be anywhere | meshax |
| Waves | how high each wave is | no places at all | does not apply | spectraldiffx |

Boxes with rows and columns are called *structured*, and triangles *unstructured*. That is the difference that matters for speed: in a row, the neighbour is the next number in memory, and in a mesh you have to look it up. *Regular* and *irregular* say whether the pieces have one size.

(btw-domains)=
### Which method for which domain?

A domain is the shape of the sea and what its edges do. ★ is where a method is at its best, ● means that it works, ○ means that it works with a loss you should know about, and – means that we can't do it. These marks are our judgement, and the notebooks are there to test it.

| Domain | Uniform boxes | Stretched boxes | Triangles | Waves |
| --- | --- | --- | --- | --- |
| Periodic box | ● | ○ nothing to stretch towards | – no periodic meshes yet | ★ Fourier |
| Channel | ● | ★ thin currents at a wall | ○ needs open ends | ● Fourier along, sines across |
| Closed basin | ● | ★ thin currents at a wall | ● | ★ sines and cosines |
| Basin with an island | ○ a staircase coast | ○ a staircase coast | ★ | ○ mended by a small matrix |
| Open box | ● | ● | ● named open edges | ○ only with smooth edges |
| Real coast | ○ a staircase coast | ○ a staircase coast | ★ tracers and balanced flow only | ○ for a solve, mended by a matrix that grows with the coast |
| Band of latitudes | ● | ● | ○ ragged edges | – |
| Whole globe | – stops short of the poles | – stops short of the poles | ● tracers and balanced flow only | ★ ⚒ spherical harmonics |
| Water column | ○ | ★ thin layers | – | ★ Chebyshev |

**Periodic box:** what leaves on one side comes back on the other. **Channel:** periodic one way, with walls the other way. **Closed basin:** walls all round. **Open box:** water, waves or salt can come in and go out. **Real coast:** walls that follow a map. **Band of latitudes:** a channel that goes round the planet.

(btw-scenarios)=
## The scenarios

A scenario is what we simulate: the shape of the sea, its constants, what pushes on it and how it starts. Most of ours are *idealised*, a made-up sea that isolates one idea. A 📍 marks a *region*, a real place with its own coast.

| Scenario | What you would see | Domain | Used in |
| --- | --- | --- | --- |
| Warm eddy | a patch of warm water, carried and mixed | periodic box | 1 |
| Ocean eddies | hundreds of swirls that merge and shred | periodic box | 3, 9 |
| Ocean swell | long waves that cross water | periodic box | 3 |
| Temperature front | warm water beside cold, with a sharp edge | periodic box | 5, 7, 8 |
| Solitons inside the sea | single waves that meet and pass through each other | periodic box | 6 |
| Ash cloud | something carried by a wind, with a sharp edge | periodic box | 7, 11 |
| Lake | water with walls around it | closed basin | 2 |
| Double gyre | two swirls the size of an ocean, driven by wind; a cartoon of the North Atlantic | closed basin | 9 |
| Island sea | a square sea with an island in it | basin with an island | 1, 2, 4, 5, 8, 9, 10, 11 |
| River plume | fresh water that enters at one side and leaves at another | open box | 2, 4, 5, 7, 11 |
| Strait | water squeezed through a gap | open box | 9, 11 |
| Tsunami | one long wave, from the open ocean to a harbour | open box | 12 |
| Mediterranean 📍 | a sea with a real coast | real coast | 12 |
| Globe, planetary waves | a whole round planet | whole globe | 2, 5, 6 |
| Wind on the sea surface | a thin layer that turns with depth | water column | 6 |

(btw-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector, a bold capital is a matrix, and $N$ counts things.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $x$, $y$, $z$ | numbers | a place: to the east, to the north and up, in m |
| $t$, $\Delta t$ | numbers | time, and the length of one step, in s |
| $N_x$, $N_y$; $\Delta x$, $\Delta y$ | numbers | how many boxes there are each way, and how wide one is, in m |
| $N_v$, $N_e$, $N_c$ | numbers | how many corners, edges and triangles a mesh has |
| $\phi$ | a number at each place | anything the current carries: heat, salt, ash |
| $\mathbf{u} = (u, v)$ | $(2,)$ at each place | the current, to the east and to the north, in m s⁻¹ |
| $\psi$ | a number at each place | the streamfunction, with $u = -\partial_y \psi$ and $v = \partial_x \psi$, in m² s⁻¹ |
| $\zeta = \partial_x v - \partial_y u$ | a number at each place | the vorticity: how fast the water spins, in s⁻¹ |
| $\eta$, $H$, $g$ | numbers | the height of the surface and the depth at rest, in m, and gravity, 9.81 m s⁻² |
| $c_0 = \sqrt{g H}$ | a number | the speed of a long surface wave, in m s⁻¹ |
| $f$, $L_d$ | numbers | how strongly the planet's turning acts, in s⁻¹, and the deformation radius, the size at which it matters as much as gravity, in m |
| $\kappa$, $\nu$ | numbers | mixing of a carried thing and of the current, in m² s⁻¹ |
| $w_i$ | a number per control volume | the area of a box, a triangle or the cell around a corner, in m² |
| $F_e$ | $(N_e,)$ | the water that crosses edge $e$ in a second, for each metre of depth, in m² s⁻¹ |
| $\hat{\phi}$ | a number per wall or edge | the value that a scheme puts there |

$\partial_x$ is a slope to the east, and $\partial_t$ is a rate of change in time. $\nabla = (\partial_x, \partial_y)$ is the gradient, $\nabla \cdot \mathbf{u}$ is the divergence and $\nabla^2$ is the Laplacian. An index $i$ counts boxes to the east and $j$ to the north, and $i + \frac{1}{2}$ is the wall between box $i$ and box $i + 1$. $O(\Delta x^p)$ means an error that shrinks by $2^p$ when the boxes are halved. A hat over a field in chapter 6 is its height in one wave.

(btw-course)=
## The series

**What it is.** Part I writes one sea down in all three ways. Parts II, III and IV take the ways one at a time: boxes, triangles and waves. Parts V and VI are the two jobs that every model has: carrying things from one place to the next, and solving for a field that depends on every place at once. Each job is done on boxes and then on triangles, with waves wherever they help. Part VII puts the answers side by side, and ends on a real coast.

**The essence.** The method decides what you can't see, so choose it by what you can't afford to miss.

**Objectives.** By the end of the series you can:

- say what a number in a model stands for, and what it leaves out;
- build a grid with land in it, or a mesh that follows a coast;
- carry a sharp edge without smearing it and without inventing anything;
- find the flow from its spin, around an island, in four different ways;
- compare two methods fairly, by error against cost;
- choose one for a problem of your own, and say why.

(btw-part-1)=
## Part I · One equation, three ways to write it down

*What does a computer keep of a smooth sea?*

**What it is.** Before any method there is a choice: which numbers stand for the sea. This part makes the choice three times on the same small problem, and then sets up the ruler that the whole series uses to measure who is wrong and by how much.

**The essence.** A method is a promise about what each number means.

**Objectives.** By the end of the part you can:

- write one field as averages, as values at corners and as waves;
- measure an error so that two methods can be compared.

(btw-ch1)=
### 1 · The same sea three times

**Level 1 · sentence.** One equation, solved three ways on the same sea.

**ELI5.** You want to tell a friend about a painting over the phone. You can lay a grid of squares on it and read out the average colour of each one. You can put pins where the picture changes a lot, and read out the colours at the pins. Or you can say "mostly blue, with slow stripes and a few quick ones". Your friend can paint something from each of these. None of the three is the painting, and each one loses something different.

**What it is.** The first notebook takes a sea with an island and writes it down as averages of boxes, as values at the corners of triangles, and as heights of waves. It then rebuilds the sea from each list and looks at what is gone. The second carries and mixes one warm patch for a few days in all three ways, with ten lines of code each. The third is about being wrong on purpose. It picks an answer first, works out the problem that this answer solves, and uses it to check how fast each method improves.

**The essence.** You never compute the sea, only the numbers you chose to keep.

**Objectives.** By the end of the chapter you can:

- turn a field into boxes, triangles or waves, and back;
- say what each of the three can't represent;
- measure the order of a method;
- make up an exact answer to test any code against.

**Symbols.** $\bar{\phi}_i$ is the average of $\phi$ over control volume $V_i$, which has the area $w_i$. $\phi_v$ is the value at corner $v$, and $\lambda_v(x, y)$ is 1 at that corner and falls to 0 at its neighbours. $\hat{\phi}_k$ is the height of wave $k$, a complex number. $\phi^\star$ is the exact answer, $e$ is the error and $p$ is the order. $h$ is the size of a piece in m, whatever its shape.

**Key equations**

- Boxes keep averages: $\bar{\phi}_i = \frac{1}{w_i} \int_{V_i} \phi \mathrm{d}A$
- Corners keep values, with straight lines in between: $\phi(x, y) \approx \sum_v \phi_v \lambda_v(x, y)$
- Waves keep heights: $\phi(x) \approx \sum_k \hat{\phi}_k e^{\mathrm{i} k x}$
- The same problem for all three: $\partial_t \phi + \nabla \cdot (\mathbf{u} \phi) = \kappa \nabla^2 \phi + s$
- A made-up answer: choose $\phi^\star$, and set $s = \partial_t \phi^\star + \nabla \cdot (\mathbf{u} \phi^\star) - \kappa \nabla^2 \phi^\star$
- One number for the error: $e = \left( \sum_i w_i (\phi_i - \phi^\star_i)^2 / \sum_i w_i \right)^{1/2}$, and the order is $p = \log_2 (e_h / e_{h/2})$

**Under the hood.** [`CartesianCGrid2D`](xref:api#gridax.CartesianCGrid2D) and [`area_mean`](xref:api#gridax.area_mean) from gridax, `plane_geometry` and `area_mean` from meshax, and `FourierGrid2D` with `SpectralDerivative2D` from spectraldiffx.

**Read more.** gridax: [the C-grid](cgrid_discretization.md). meshax: [the design](https://jejjohnson.github.io/meshax/design/). spectraldiffx: [an overview](https://jejjohnson.github.io/spectraldiffx/overview/).

**Where it breaks.** Compare the average of a box with the exact value at its middle, and you measure an error that isn't there. The two differ by a little even when the method is perfect, and that difference shrinks like $O(h^2)$. So a very good method looks like a second-order one, and you go looking for a bug. The exact answer has to be averaged over the same boxes first.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | A sea becomes a list of numbers: box averages, corner values, wave heights | noun | `area_mean` (primitive) | island sea | all three | averages, values, coefficients, what each one loses | new |
| 1.2 ★ | One warm patch, carried three ways | adverb | — | warm eddy | all three | one equation, three short codes, the same picture | new |
| 1.3 ★ | How wrong is it, and how fast does it get better? Error, order, and a made-up answer to check against | verb | — | warm eddy | all three | norms, order, manufactured solutions | new |

(btw-part-2)=
## Part II · Boxes

*Where does each number live?*

**What it is.** A grid is more than a list of points. It says what each number means, which numbers are neighbours, and where the walls and the land are. This part builds one with care, because most mistakes in a model are made here and show up much later.

**The essence.** Heat lives in the box and the current lives on its walls.

**Objectives.** By the end of the part you can:

- place each field where its slope will be needed;
- build a grid with land, with uneven boxes or on a globe;
- say how well a stencil sees a wave.

(btw-ch2)=
### 2 · Boxes and walls

**Level 2 · noun.** The boxes, and the walls between them.

**ELI5.** Think of a house with many rooms and a counter at every door. If you know how many people went through each door, you know how many are in each room, and nobody gets lost. So you keep the crowd in the rooms, and the counting at the doors. A room with no doors is land. And around the house you build a ring of pretend rooms, so that every real room has neighbours.

**What it is.** The first notebook follows the budget of one box, with a river running into the sea. The second moves the current onto the walls between the boxes, and shows a pattern that a plain grid can't feel at all. The third adds land with one mask, and the ring of extra boxes that holds the edge. The fourth makes the boxes uneven: on a globe, in a stretched water column, and in layers that move up and down.

**The essence.** What leaves one box enters the next, so the total can only change at the edge.

**Objectives.** By the end of the chapter you can:

- write the budget of a box as four fluxes;
- place heat, current and spin on a staggered grid;
- add an island with one array;
- measure boxes that are not all the same size.

**Symbols.** $A_{i,j}$ is the area of box $(i, j)$ and $\phi_{i,j}$ is the mean of $\phi$ over it. $\mathcal{F}$ is the flux through a wall, for each metre of the wall. $m_{i,j}$ is the mask, 1 for water and 0 for land, so the whole mask is $(N_y, N_x)$. $R$ is the radius of the planet, $\lambda$ is longitude and $\varphi$ is latitude.

**Key equations**

- One box: $A_{i,j} \partial_t \phi_{i,j} = -\Delta y (\mathcal{F}_{i+\frac{1}{2},j} - \mathcal{F}_{i-\frac{1}{2},j}) - \Delta x (\mathcal{F}_{i,j+\frac{1}{2}} - \mathcal{F}_{i,j-\frac{1}{2}})$
- The whole sea: $\partial_t \sum_{i,j} A_{i,j} \phi_{i,j}$ is only what crosses the outer edge, because every inner wall is counted twice with opposite signs
- Staggered: $\partial_t u_{i+\frac{1}{2}} = -g (\eta_{i+1} - \eta_i) / \Delta x$, with two neighbours and no gap between them
- A wall with land on either side is shut: $m^u_{i+\frac{1}{2},j} = m_{i,j} m_{i+1,j}$
- On a globe: $\Delta x = R \cos \varphi \Delta \lambda$ and $\Delta y = R \Delta \varphi$

**Under the hood.** [`CartesianCGrid2D`](xref:api#gridax.CartesianCGrid2D), [`StretchedCGrid2D`](xref:api#gridax.StretchedCGrid2D) and [`SphericalCGrid2D`](xref:api#gridax.SphericalCGrid2D) from gridax hold the widths and areas. [`Mask2D`](xref:api#gridax.Mask2D) works out the mask on every wall and corner from the one in the boxes. [`CField`](xref:api#gridax.CField) is an array that knows where on the grid it lives.

**Read more.** gridax: [the C-grid](cgrid_discretization.md), [masks](masks.md), [fields](fields.md), [layers and 3-D](multilayer_vs_3d.md).

**Where it breaks.** Put a checkerboard on the surface of a lake, 10 cm up in one box and 10 cm down in the next, with boxes of 1 km. On a plain grid the slope of the surface is exactly zero, so the pattern stays for ever. On the staggered grid the same surface pushes the water with 0.00196 m s⁻², and it starts to fall at once.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | What comes in, minus what goes out: the budget of one box | noun | `CartesianCGrid2D` (structure) | river plume | boxes | cell means, fluxes through walls, a total that closes | new |
| 2.2 ★ | Why the current sits on the walls: staggering, and the pattern a plain grid can't see | adjective | `CartesianCGrid2D` (structure) | lake | boxes | collocated and staggered grids, the checkerboard, the four kinds of points | rework, [sesmax, the C-grid and boundaries](https://jejjohnson.github.io/sesmax/cgrid-and-boundaries/) |
| 2.3 ★ | Land, sea and the line between: one mask and a ring of ghost boxes | noun | `Mask2D` (structure) | island sea | boxes | one mask for centres, walls and corners, ghost boxes, dry boxes | rework, [gridax, masks](notebooks/demo_masks.ipynb) |
| 2.4 | Round planets, uneven boxes: spheres, stretched levels, layers | adjective | `SphericalCGrid2D` (structure) | globe | stretched boxes | widths and areas, longitude and latitude, stretched levels, moving layers | new |

(btw-ch3)=
### 3 · Reading the neighbours

**Level 2 · verb.** Take a slope from the neighbours.

**ELI5.** You are standing on a hill in thick fog, and you want to know how steep it is. You can ask a friend one step ahead and a friend one step behind how high they are. With two friends you get a fair guess, and with four you get a better one. But if the ground goes up and down between you and your friends, none of you will notice. On a grid, short waves are bumps like that: the computer sees them poorly, so it moves them too slowly.

**What it is.** The first notebook makes a slope from two boxes and then from more, and measures how fast a wave travels on the result. The second builds spin and squeeze from the same differences. It shows that some sums cancel to the last digit on a staggered grid, whatever the field looks like.

**The essence.** A stencil is a pair of glasses, and short waves are always out of focus.

**Objectives.** By the end of the chapter you can:

- work out the weights of a stencil, and measure its order;
- predict how late a wave will arrive because of the grid;
- compute spin and squeeze on a staggered grid;
- name the identities that your grid keeps exactly.

**Symbols.** $a_m$ is the weight of the neighbour $m$ boxes away. $k$ is the wavenumber of a wave, $2 \pi$ over its length, and $k_\text{grid}$ is the wavenumber that the grid sees in its place.

**Key equations**

- A slope from neighbours: $\partial_x \phi \approx \frac{1}{\Delta x} \sum_m a_m \phi_{i+m}$, with an error of $O(\Delta x^p)$
- What a plain grid sees: $k_\text{grid} = \sin(k \Delta x) / \Delta x$; on a staggered one: $k_\text{grid} = 2 \sin(k \Delta x / 2) / \Delta x$
- A wave on the grid travels at $c_0 k_\text{grid} / k$, which is always slower
- Spin and squeeze: $\zeta = \partial_x v - \partial_y u$ and $\delta = \partial_x u + \partial_y v$
- Exact on the grid: the spin of a gradient is zero, and the squeeze of $(-\partial_y \psi, \partial_x \psi)$ is zero

**Under the hood.** [`gridax.difference`](xref:api#gridax.difference) and [`interpolate`](xref:api#gridax.interpolate) move between the points of the grid. [`curl`](xref:api#gridax.curl), [`divergence`](xref:api#gridax.divergence), [`gradient`](xref:api#gridax.gradient) and [`grad_perp`](xref:api#gridax.grad_perp) are built from them.

**Read more.** gridax: [stencils](stencils.md), [interpolation](interpolation.md), [spatial operators](spatial_operators.md).

**Where it breaks.** A swell whose waves are only four boxes long runs at 64% of its true speed on a plain grid, at 90% on a staggered one and at 97.5% with a wider staggered stencil. On the plain grid the energy of those waves doesn't move at all: the crests crawl forward and the group stands still.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | A slope from a few boxes: weights, order, and waves that run slow on a grid | verb | `difference` (primitive) | ocean swell | boxes | weights from a Taylor series, order, waves that run late | rework, [spectraldiffx, grid against waves](https://jejjohnson.github.io/spectraldiffx/ps-vs-fd2-eigenvalues/) |
| 3.2 ★ | Spin and squeeze: vorticity, divergence, and sums that cancel to the last digit | verb | `curl` (primitive) | ocean eddies | boxes | curl, divergence, identities that hold to rounding | new |

(btw-part-3)=
## Part III · Triangles

*What if the boxes followed the coast?*

**What it is.** On a grid an island is a staircase, and a fine box in one strait means a fine row and a fine column all the way across the sea. Triangles have neither problem. They follow the coast, and they can be small in one place only. The price is bookkeeping: nobody has a neighbour "to the east" any more, so the mesh has to remember who touches whom.

**The essence.** You trade rows and columns for a list of neighbours, and the coast comes with it.

**Objectives.** By the end of the part you can:

- make a mesh of a sea with land in it, and say if it is good enough;
- write a budget for a triangle, with the right signs;
- choose between corners and triangles as the home of a field.

(btw-ch4)=
### 4 · From a coast to a mesh

**Level 2 · noun.** The mesh, cut to fit the coast.

**ELI5.** You want to cover the floor of a strange-shaped room with tiles. With square tiles you get a ragged edge along every curved wall. With triangles you can follow the wall, and use tiny ones in the corner where you need detail and big ones in the middle. But don't make them long and thin. A thin tile breaks easily, and it only takes one bad tile to slow down the whole job.

**What it is.** The first notebook lays points that crowd near the shore and joins them into triangles. The second cuts out the land. It removes the puddles and the corners where two bits of sea touch at one point, and gives every open edge a name. The third asks whether the mesh is any good. It looks for thin triangles, moves the corners to even them out, and works out what the smallest triangle does to the time step.

**The essence.** The mesh is where you decide what you will see, and what you will pay for it.

**Objectives.** By the end of the chapter you can:

- ask for small triangles near a coast and large ones offshore;
- cut a mesh to the sea, and count its coastlines;
- name the open edges, so that water can come in and go out;
- read a quality report, and find the triangle that sets the step.

**Symbols.** $h(\mathbf{s})$ is the spacing you ask for at the place $\mathbf{s}$, $(2,)$, and $d(\mathbf{s})$ is its distance to the coast, both in m. $h_\text{fine}$ is used within a band of width $b$ along the coast and $h_\text{coarse}$ elsewhere. $N_\text{island}$ counts the islands. $\gamma^-$ and $\gamma^+$ are the two angles that look at an edge from either side. $w_c$ is the area of triangle $c$.

**Key equations**

- What you ask for: $h(\mathbf{s}) = h_\text{fine}$ if $d(\mathbf{s}) \le b$, and $h_\text{coarse}$ if not
- What it costs: about $\int \frac{4}{\sqrt{3}} h(\mathbf{s})^{-2} \mathrm{d}A$ triangles, so half the spacing is four times the triangles
- How to join the points: in a Delaunay mesh no corner lies inside the circle through another triangle, so $\gamma^- + \gamma^+ \le 180°$ at every inner edge
- A check that costs nothing: $N_v - N_e + N_c = 1 - N_\text{island}$ for one connected sea on the plane
- Evening it out: each inner corner moves towards the middle of its neighbours
- The step: $\Delta t \le w_c / \sum_{e \in c} \max(\sigma_{ce} F_e, 0)$ in every triangle, so the smallest one with a strong current decides ($\sigma_{ce}$ is a sign, explained in chapter 5)

**Under the hood.** `build.Graded`, `build.lattice`, `build.triangulate` and `build.smooth` from meshax make the mesh. `select_cells` keeps the sea, `clean` removes puddles and pinched corners, `tag_edges` names the open edges, and `quality` and `courant_number` judge the result.

**Read more.** meshax: [the quickstart](https://jejjohnson.github.io/meshax/quickstart/), [the design](https://jejjohnson.github.io/meshax/design/), [the API of `meshax.build`](https://jejjohnson.github.io/meshax/reference/build/).

**Where it breaks.** One thin triangle in a narrow strait has a tiny area and a strong current through it, so its limit on the step is far below everyone else's. The whole sea then takes the small step, and the mesh that was meant to save time is slower than the boxes. Nothing warns you unless you ask for the largest Courant number and look at where it is.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | A coast is not a staircase: points that crowd at the shore, and the triangles between them | noun | `meshax.build.Graded` (strategy) | island sea | triangles | a spacing that follows the coast, nested points, Delaunay triangles | rework, [meshax, quickstart](https://jejjohnson.github.io/meshax/quickstart/) |
| 4.2 ★ | Cut out the land: puddles, pinched corners, and a name for every open edge | verb | `meshax.clean` (primitive) | river plume | triangles | keeping the sea, cleaning, coastlines, tags for open edges | rework, [meshax, quickstart](https://jejjohnson.github.io/meshax/quickstart/) |
| 4.3 ★ | Is this mesh any good? Thin triangles, small ones, and the step they force | adjective | `meshax.quality` (primitive) | island sea | triangles | angles, smoothing, the Courant number of the worst triangle | new |

(btw-ch5)=
### 5 · What touches what

**Level 2 · noun.** The tables that say which triangle touches which.

**ELI5.** In a street with numbered houses it is easy to find your neighbours: one up, one down. In an old town with crooked alleys you need a little book. It says who shares a wall with whom, and which side of the wall you are on. The second part matters. If you and your neighbour both write down "ten apples went that way", you have to agree on what "that way" means, or the apples get counted twice.

**What it is.** The first notebook makes the little book: for each edge its two ends and its two triangles, and a sign for each side. It then writes the budget of a triangle with a river running in. The second gives a field two possible homes, the triangles or the cells around the corners, and shows what each is good for. The third finds a slope without any rows or columns, with two recipes. The fourth wraps the mesh around a globe, where no triangle is special.

**The essence.** Every edge has two sides and one direction, and the signs do the rest.

**Objectives.** By the end of the chapter you can:

- read the tables that say what touches what;
- write a divergence as a signed sum over edges;
- choose corners or triangles for a field, and match the flux to it;
- compute a gradient that is right on a crooked mesh.

**Symbols.** $\sigma_{ie}$ is $+1$ if a positive flux through edge $e$ leaves control volume $i$ and $-1$ if it enters. $\ell_e$ is the length of edge $e$ and $d_e$ is the distance between the centres on its two sides, both in m. $w_v$ is the area of the cell around corner $v$ and $w_c$ is the area of triangle $c$. $\mathbf{s}_i$ is the centre of volume $i$, $(2,)$, and $\mathbf{g}$ is a slope, $(2,)$. $a$ and $b$ are the two ends of an edge.

**Key equations**

- The budget of one volume: $\frac{\mathrm{d} \bar{\phi}_i}{\mathrm{d} t} = -\frac{1}{w_i} \sum_{e \in \partial i} \sigma_{ie} F_e \hat{\phi}_e$
- The whole sea: each inner edge appears twice, once with $+1$ and once with $-1$, so only the open edges are left
- A current that never piles up: $F_e = \psi_a - \psi_b$, because the three differences around a triangle add up to zero
- The cell around a corner, the simple way: $w_v = \frac{1}{3} \sum_{c \ni v} w_c$
- Slope from the edges: $\nabla \phi \approx \frac{1}{w_i} \sum_e \sigma_{ie} \ell_e \mathbf{n}_e (\hat{\phi}_e - \bar{\phi}_i)$, with $\mathbf{n}_e$ the direction across the edge
- Slope from the neighbours: $\min_{\mathbf{g}} \sum_j \Vert \Delta \mathbf{s}_j \Vert^{-2} (\phi_j - \phi_i - \mathbf{g} \cdot \Delta \mathbf{s}_j)^2$ with $\Delta \mathbf{s}_j = \mathbf{s}_j - \mathbf{s}_i$, which is exact for a straight slope on any mesh

**Under the hood.** `TriMesh` from meshax holds the tables and `MeshGeometry` the sizes. `divergence`, `gradient`, `curl` and `laplacian` take `at="vertex"` or `at="cell"`. `MedianDual` and `VoronoiDual` are two ways to share a triangle among its corners, `GreenGauss` and `LeastSquares` are the two recipes for a slope, and `icosphere` with `sphere_geometry` makes the globe.

**Read more.** meshax: [vertices or triangles](https://jejjohnson.github.io/meshax/quickstart/), [the design](https://jejjohnson.github.io/meshax/design/), [the operators](https://jejjohnson.github.io/meshax/reference/operators/).

**Where it breaks.** Halve the triangles and the slope from the edges gets better on average, but not everywhere: on a globe of triangles the worst one stays 16% off however fine the mesh. The Laplacian at a corner does the same. It stays about 13% off on that globe, and where two sizes of triangle meet it can be 100% off. Yet the answer of a solve that uses it does get better, because there the errors of neighbours cancel. So look at the worst triangle and at the average, because they tell different stories.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | Who shares this edge, and which way does it point? The budget of one triangle | noun | `meshax.TriMesh` (structure) | river plume | triangles | tables of neighbours, signs, a total that closes, open edges | new |
| 5.2 ★ | Corner or middle? Two homes for a field, and the cell each one owns | noun | `meshax.MedianDual` (strategy) | island sea | triangles | the dual cell, a flux that matches its home, what each home is good for | new |
| 5.3 | A slope with no rows or columns: two recipes, and where each goes wrong | adverb | `meshax.LeastSquares` (strategy) | temperature front | triangles | a slope from the edges, a slope from a fit, the worst triangle against the average | new |
| 5.4 | No poles, no seams: a globe made of triangles | noun | `meshax.icosphere` (setup) | globe | triangles | the icosphere, areas on a sphere, no small cells at the poles | new |

(btw-part-4)=
## Part IV · Waves

*What if every number covers the whole domain?*

**What it is.** A box knows one place. A wave covers the whole domain, and a smooth field is a short list of waves. This part gives up the boxes, gains a great deal of accuracy, and finds out what it costs.

**The essence.** A slope becomes a multiplication, and a product becomes the hard part.

**Objectives.** By the end of the part you can:

- say when waves beat boxes, and when they don't;
- keep a product from making false waves.

(btw-ch6)=
### 6 · Spectral methods

**Level 2 · noun.** The waves, where a slope is a multiplication.

**ELI5.** You can describe a tune by drawing the wiggle of the air, or by writing down its notes. With notes, some things get very easy: to make the tune twice as fast, you just change each note. But play two tunes at the same time and new notes appear that were in neither. If your notebook has no line for a note that high, it gets written on the wrong line, and the music turns to noise.

**What it is.** The first notebook takes a slope by multiplying, and meets the false waves that a product makes, on waves that live inside the sea. The second puts walls back, with points that crowd towards them. The third goes all the way round a planet, poles included.

**The essence.** On a smooth field with no coast, nothing beats a short list of waves.

**Objectives.** By the end of the chapter you can:

- differentiate with a Fourier transform;
- remove the false waves from a product;
- choose between Fourier, Chebyshev and spherical harmonics;
- say what a coast does to a sum of waves.

**Symbols.** $\hat{\phi}_k$ is the part of $\phi$ in the wave with wavenumber $k$, a complex number. $N$ is the number of points in one direction, and $k_\text{max}$ is the highest wavenumber they can hold. $T_m$ is the $m$-th Chebyshev polynomial, and $a_m$ is its coefficient. $Y_\ell^m$ is a spherical harmonic with total wavenumber $\ell$ and $m$ waves around the planet, $R$ is the radius, $\lambda$ longitude and $\varphi$ latitude.

**Key equations**

- A slope is a multiplication: $\widehat{\partial_x \phi}_k = \mathrm{i} k \hat{\phi}_k$
- A product makes new waves: $k_1$ and $k_2$ give $k_1 + k_2$, and past $k_\text{max}$ the grid mistakes it for $k_1 + k_2 - 2 k_\text{max}$
- The two-thirds rule: set $\hat{\phi}_k = 0$ for $\vert k \vert > \frac{2}{3} k_\text{max}$
- With walls: $\phi(x) = \sum_m a_m T_m(x)$ at the points $x_j = \cos(\pi j / N)$
- On a planet: $\nabla^2 Y_\ell^m = -\ell (\ell + 1) Y_\ell^m / R^2$

**Under the hood.** `FourierGrid2D`, `SpectralDerivative2D` and `SpectralFilter2D` from spectraldiffx, with `ChebyshevGrid1D` and `SphericalHarmonicTransform` for the other two geometries. The same turbulence with waves and with boxes is a notebook of [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/#pib-ch6).

**Read more.** spectraldiffx: [Fourier](https://jejjohnson.github.io/spectraldiffx/fourier/), [Chebyshev](https://jejjohnson.github.io/spectraldiffx/chebyshev/), [spherical harmonics](https://jejjohnson.github.io/spectraldiffx/spherical/).

**Where it breaks.** Run turbulence on 128 by 128 points without viscosity. With the two-thirds rule the energy stays the same to four digits for as long as we ran it. Without the rule the energy is still right to 0.03% halfway to the end, and then the run is gone, before an eddy has turned once.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | A slope is a multiplication: Fourier, and the false waves a product makes | verb | `spectraldiffx.SpectralDerivative2D` (structure) | solitons inside the sea | waves | derivatives by multiplying, false waves, the two-thirds rule | rework, [spectraldiffx, solitons](https://jejjohnson.github.io/spectraldiffx/kdv/), [spectraldiffx, products](https://jejjohnson.github.io/spectraldiffx/pseudospectral-part2/) |
| 6.2 | Crowd the points at the wall: Chebyshev | noun | `spectraldiffx.ChebyshevGrid1D` (structure) | wind on the sea surface | waves | points at the wall, boundary layers, solves with walls | new |
| 6.3 | All the way round, poles included: spherical harmonics | noun | — | planetary waves | waves | harmonics, planetary waves, no trouble at the pole | new ⚒ |
(btw-part-5)=
## Part V · Move it, mix it

*What carries a thing from cell to cell?*

**What it is.** Nearly every model carries something and mixes something. Both are fluxes through walls. The trouble is that a wall needs one value, and we only have the two on either side. This part answers that question for boxes and then for triangles. What changes is where you look for the next neighbour, and the idea stays.

**The essence.** The whole subject is one question: what is the value at the wall?

**Objectives.** By the end of the part you can:

- choose a scheme by what you can't accept;
- treat a coast with care, on a grid and on a mesh;
- add only as much mixing as the grid needs.

(btw-ch7)=
### 7 · Through the walls of a box

**Level 2 · verb.** Move and mix a field through the walls of a box.

**ELI5.** A cloud of ash has a sharp edge: ash on this side, clean air on that side. The computer has to push the cloud from box to box. A careful helper always passes on the average, and after a while the cloud is a smudge. A bold helper guesses the shape of the edge, and gets it wrong in a funny way: somewhere there is less than no ash. A clever helper is bold where the cloud is smooth, and careful at the edge.

**What it is.** The first notebook shows the two ways to be wrong, with the simplest schemes of each kind. The second adds limiters and WENO, which look at the data before they decide, and runs them in two dimensions. The third goes to a coast, where half of the stencil is on land, and then up and down through the water. The fourth is about mixing: ordinary, fourth-order, and the stress that slows a current.

**The essence.** You can have a sharp edge or a simple scheme, and not both.

**Objectives.** By the end of the chapter you can:

- say from a picture what kind of scheme made it;
- keep a tracer between its smallest and its largest value;
- narrow a stencil near land;
- remove noise at the size of a box and leave the eddies alone.

**Symbols.** $\hat{\phi}_{i+\frac{1}{2}}$ is the value that a scheme puts at the wall. $\rho$ compares the slope behind the wall with the slope at it, and $\chi(\rho)$ is the limiter, a number from 0 to 2. $\omega_s$ are the weights of WENO, one for each small stencil $s$, and $\hat{\phi}^{(s)}$ is what that stencil says. $\kappa_4$ is fourth-order mixing, in m⁴ s⁻¹.

**Key equations**

- Carrying is a flux: $\partial_t \phi = -\nabla \cdot (\mathbf{u} \phi)$, with $\mathcal{F}_{i+\frac{1}{2}} = u_{i+\frac{1}{2}} \hat{\phi}_{i+\frac{1}{2}}$
- Careful: $\hat{\phi}_{i+\frac{1}{2}} = \phi_i$ when the current goes to the east, which mixes like $\kappa_\text{false} = u \Delta x / 2$
- Bold: $\hat{\phi}_{i+\frac{1}{2}} = \frac{1}{2} (\phi_i + \phi_{i+1})$, which wiggles
- With a limiter: $\hat{\phi}_{i+\frac{1}{2}} = \phi_i + \frac{1}{2} \chi(\rho) (\phi_{i+1} - \phi_i)$
- WENO: $\hat{\phi} = \sum_s \omega_s \hat{\phi}^{(s)}$, where a stencil that crosses the edge gets almost no weight
- Mixing: $\partial_t \phi = \nabla \cdot (\kappa \nabla \phi)$, and fourth order $-\kappa_4 \nabla^4 \phi$, which takes 16 times less from a wave that is twice as long

**Under the hood.** [`gridax.advect`](xref:api#gridax.advect) takes the scheme as an object: [`Upwind`](xref:api#gridax.schemes.Upwind), [`Centred`](xref:api#gridax.schemes.Centred), [`TVD`](xref:api#gridax.schemes.TVD) or [`WENO`](xref:api#gridax.schemes.WENO). Near a coast it falls back to narrower stencils. [`diffuse`](xref:api#gridax.diffuse), [`biharmonic`](xref:api#gridax.biharmonic) and [`stress_divergence`](xref:api#gridax.stress_divergence) do the mixing.

**Read more.** gridax: [advection](advection.md), [schemes](schemes.md), [spatial operators](spatial_operators.md).

**Where it breaks.** Turn a round ash cloud once, on 100 by 100 boxes, with a true maximum of 1. The careful scheme leaves 0.41 of it. The bold one ends between −0.42 and 1.53, so a warning based on it would invent ash in clean air. With a limiter or with WENO the cloud stays between 0 and 1.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Smear or wiggle: the choice every transport scheme makes | adverb | `Upwind` (strategy) | ash cloud | boxes | upwind, centred, false mixing, over- and undershoots | rework, [gridax, 1-D schemes](notebooks/advection_1d_schemes.ipynb), [sesmax, step 2](https://jejjohnson.github.io/sesmax/step02-nonlinear-convection-1d/), [sesmax, step 5](https://jejjohnson.github.io/sesmax/step05-linear-convection-2d/) |
| 7.2 ★ | Sharp edges that stay sharp: limiters and WENO, in two dimensions | adverb | `WENO` (strategy) | ash cloud | boxes | limiters, WENO, one turn of a cloud | rework, [gridax, rotation](notebooks/advection_2d_rotation.ipynb), [sesmax, step 6](https://jejjohnson.github.io/sesmax/step06-nonlinear-convection-2d/) |
| 7.3 | Up against the coast, and up through the water: narrower stencils, vertical fluxes | adjective | `advect_vertical` (primitive) | river plume | boxes | stencils beside land, vertical carrying, mixing up and down | rework, [gridax, with a coast](notebooks/advection_2d_masked.ipynb) |
| 7.4 ★ | Smooth only what the grid can't hold: diffusion, fourth-order diffusion, stress | verb | `diffuse` (primitive) | temperature front | boxes | second and fourth order, noise at the size of a box, stress | rework, [sesmax, step 7](https://jejjohnson.github.io/sesmax/step07-diffusion-2d/) |

(btw-ch8)=
### 8 · Through the edges of a triangle

**Level 2 · verb.** Move and mix a field through the edges of a triangle.

**ELI5.** People leave a crowded square through crooked alleys. To guess how many will come out at the end of one, it helps to know if the crowd gets thicker or thinner towards that side. In a straight street you just look at the person behind you. In a crooked square there is no "behind", so you look all the way around, and you work out which way the crowd leans. And you never guess more people than you can see anywhere around you.

**What it is.** The first notebook carries a patch around an island on triangles. It starts with the careful scheme, which takes the value from where the water comes from, and then lets that value lean along the slope of chapter 5. A limiter looks at all the neighbours and holds the guess between the smallest and the largest. The second mixes across crooked edges. Two neighbours are enough if the line between their centres crosses the edge at a right angle, and if it doesn't, the answer is wrong in a way that finer triangles don't cure.

**The essence.** A limiter on triangles looks in every direction, because it doesn't know which one is upwind.

**Objectives.** By the end of the chapter you can:

- carry a sharp edge on a mesh, and keep its total to rounding;
- choose between a strict limiter and a smooth one;
- find the longest step that keeps a tracer positive;
- say when mixing needs only two neighbours, and change the cells when it doesn't.

**Symbols.** $\phi_\text{up}$ is the value on the side that the water comes from, $\mathbf{s}_\text{up}$ is the centre of that side and $\mathbf{s}_e$ is the middle of the edge, $(2,)$ each. $\varphi$ is the limiter, a number from 0 to 1. $\Delta$ is how far the slope would take the value at an edge away from its own, and $\Delta_\text{max}$ is how far a neighbour already is. $\mathrm{Co}$ is the Courant number: the part of a cell that is replaced in one step. $c$ and $c'$ are the triangles on the two sides of an edge.

**Key equations**

- Careful: $\hat{\phi}_e = \phi_\text{up}$
- Leaning along the slope: $\hat{\phi}_e = \phi_\text{up} + \varphi \nabla \phi_\text{up} \cdot (\mathbf{s}_e - \mathbf{s}_\text{up})$
- A strict limiter: $\varphi = \min(1, \Delta_\text{max} / \Delta)$, the smallest over the edges of the cell
- How long a step: $\mathrm{Co} \le 1$ for the careful scheme, and $\mathrm{Co} \le \frac{1}{3}$ in each stage for the leaning one with the strict limiter
- Mixing between two triangles: $\frac{\mathrm{d} \bar{\phi}_c}{\mathrm{d} t} = \frac{1}{w_c} \sum_{e \in c} \kappa \frac{\ell_e}{d_e} (\phi_{c'} - \phi_c)$, if the line between the centres is at a right angle to the edge
- Mixing between two corners: $\frac{\mathrm{d} \bar{\phi}_v}{\mathrm{d} t} = \frac{1}{w_v} \sum_{e \ni v} \kappa \frac{d_e}{\ell_e} (\phi_{v'} - \phi_v)$, with $v'$ the other end of the edge and $d_e / \ell_e = \frac{1}{2} (\cot \gamma^- + \cot \gamma^+)$

**Under the hood.** `advect` from meshax takes the scheme as an object: `Upwind`, `Centred` or `Muscl`, and `Muscl` takes `LeastSquares` or `GreenGauss` for the slope and `BarthJespersen` or `Venkatakrishnan` for the limiter. `Wall`, `Outflow` and `Dirichlet` say what happens at a named edge. `diffuse` does the mixing, and refuses triangles whose centres don't line up.

**Read more.** meshax: [the quickstart, with a table of schemes](https://jejjohnson.github.io/meshax/quickstart/), [the schemes](https://jejjohnson.github.io/meshax/reference/schemes/).

**Where it breaks.** Put the field at the corners and carry a patch along a coast with a limiter. In open water it stays between its bounds, and at the coast it dips a little below zero. A corner on the coast sits on the rim of its own cell and has neighbours on one side only, so the limiter has too little to look at. If the thing you carry must never be negative, keep it in the triangles.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | Upwind when there is no row: MUSCL, and limiters that look all the way round | adverb | `meshax.Muscl` (strategy) | island sea | triangles | upwind, a limited slope, bounds, the longest step | rework, [meshax, quickstart](https://jejjohnson.github.io/meshax/quickstart/) |
| 8.2 | Mixing across crooked edges: when two neighbours are enough, and when they lie | verb | `meshax.diffuse` (primitive) | temperature front | triangles | right angles, Voronoi cells, the sign of a cotangent | new |

(btw-part-6)=
## Part VI · The answer everyone must agree on

*What if one cell depends on all of them?*

**What it is.** Up to here a cell only talked to its neighbours. Some fields can't be found that way. The current around an eddy is felt across the whole basin at once, and the pressure that keeps water from piling up has to be right everywhere or nowhere. This part solves that kind of problem on boxes, where waves make it fast, and then on triangles, where the coast makes no trouble.

**The essence.** One field, one solve, and every cell has a say.

**Objectives.** By the end of the part you can:

- recognise a problem that needs a solve;
- pick the fastest solver that fits your walls and your coast;
- solve around an island on a mesh, and take a gradient through it.

(btw-ch9)=
### 9 · Elliptic solves on boxes

**Level 2 · verb.** Solve for the field that every box must agree on.

**ELI5.** Stretch a rubber sheet over a frame and push a finger into it. The whole sheet moves, not only the bit under your finger. If I tell you how hard every finger pushes, you can work out the shape of the sheet, but not one point at a time, because every point leans on its neighbours. If the frame is a plain rectangle there is a magic trick that makes it easy. If there is an island in the middle the trick fails, and a small extra sum repairs it.

**What it is.** All five notebooks work on boxes, and three of them borrow waves to do the solving. The first goes from spin to flow, and adds a screen that makes the pull die out with distance. The second turns the solve into a division, by writing the field as waves that fit the walls. The third puts an island in the basin, which breaks the waves, and mends them with a small matrix made once. The fourth solves the same problem by guessing and improving, with the easy solve as a helper. The fifth uses a solve to find the pressure that keeps water from being squeezed, and sends it through a strait.

**The essence.** In the right basis a solve is a division.

**Objectives.** By the end of the chapter you can:

- turn vorticity into a current, with the right walls;
- match each kind of wall to its sine or cosine;
- solve around an island, directly or by iterating;
- project a velocity so that it no longer piles up.

**Symbols.** $\lambda$ is the screening, in m⁻², which is $1 / L_d^2$ in a rotating sea, and $s$ is the right-hand side, a number in each box. $\hat{\psi}_k$ is the part of $\psi$ in wave $k$, and $\mu_k$ is what the Laplacian does to that wave, a negative number. $\mathcal{G}$ is the easy solve on the full rectangle, and $N_c$ is the number of boxes along the coast. $\mathbf{E}$ puts a number on each of those boxes, $(N_x N_y, N_c)$, $\boldsymbol{\rho}$ holds those numbers, $(N_c,)$, and $\mathbf{C}$ is the capacitance matrix, $(N_c, N_c)$. $p$ is the pressure divided by density, and $\tilde{\mathbf{u}}$ is a current before the pressure has acted.

**Key equations**

- From spin to flow: $\nabla^2 \psi = \zeta$ with $\psi = 0$ on the wall, and then $\mathbf{u} = (-\partial_y \psi, \partial_x \psi)$
- With a screen: $(\nabla^2 - \lambda) \psi = s$, whose pull fades like $e^{-\sqrt{\lambda} d}$ with the distance $d$
- A division: $\hat{\psi}_k = \hat{s}_k / (\mu_k - \lambda)$
- An island: $\psi = \mathcal{G}(s + \mathbf{E} \boldsymbol{\rho})$, where $\mathbf{C} \boldsymbol{\rho} = -\mathbf{E}^\top \mathcal{G}(s)$ and $\mathbf{C} = \mathbf{E}^\top \mathcal{G} \mathbf{E}$
- Water you can't squeeze: $\nabla^2 p = \nabla \cdot \tilde{\mathbf{u}} / \Delta t$, and then $\mathbf{u} = \tilde{\mathbf{u}} - \Delta t \nabla p$

**Under the hood.** spectraldiffx has one solver for each pair of walls, such as `DirichletHelmholtzSolver2D` and `MixedBCHelmholtzSolver2D`, and `build_capacitance_solver` for an island, which [gridax wraps](xref:api#gridax.solvers.build_capacitance_solver) for its masks. gridax has the masked operators, a multigrid solver, and [`make_spectral_preconditioner`](xref:api#gridax.solvers.make_spectral_preconditioner), which hands the easy solve to an iterative one. How the iterations work is taught in [the linear algebra series](https://jejjohnson.github.io/gaussx/tutorials/).

**Read more.** spectraldiffx: [elliptic solvers](https://jejjohnson.github.io/spectraldiffx/elliptic-solvers/), [capacitance](https://jejjohnson.github.io/spectraldiffx/capacitance/), [the transforms](https://jejjohnson.github.io/spectraldiffx/spectral-transforms/). gridax: [elliptic solvers](elliptic_solvers.md), [multigrid](multigrid_solver.md). sesmax: [sesmax, elliptic inversions](https://jejjohnson.github.io/sesmax/elliptic-inversions/).

**Where it breaks.** Put an eddy beside an island in a basin 400 km wide, and use the fast solver for a plain rectangle. It sends 5,500 m² s⁻¹ straight through the island, 38% of the whole range of the streamfunction. The capacitance method and the iterative solver both send nothing, and they agree with each other to ten digits.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | One eddy is felt everywhere: from spin to flow, and how far the pull reaches | verb | `DirichletHelmholtzSolver2D` (strategy) | ocean eddies | boxes | vorticity to streamfunction, screening, the reach of one eddy | rework, [sesmax, streamfunction](https://jejjohnson.github.io/sesmax/streamfunction-inversion/), [sesmax, screening](https://jejjohnson.github.io/sesmax/helmholtz-screening/), [sesmax, step 9](https://jejjohnson.github.io/sesmax/step09-laplace-2d/), [sesmax, step 11](https://jejjohnson.github.io/sesmax/step11-helmholtz-2d/) |
| 9.2 ★ | Turn a solve into a division: sines, cosines, and the wall each one fits | adverb | `DirichletHelmholtzSolver2D` (strategy) | double gyre | boxes | eigenfunctions of a box, sine and cosine transforms, which wall needs which | rework, [sesmax, step 10](https://jejjohnson.github.io/sesmax/step10-poisson-2d/), [spectraldiffx, elliptic solvers](https://jejjohnson.github.io/spectraldiffx/demo-elliptic-solvers/), [spectraldiffx, walls and waves](https://jejjohnson.github.io/spectraldiffx/eigenfunction-gallery/), [spectraldiffx, mixed walls](https://jejjohnson.github.io/spectraldiffx/mixed-bc-solvers/) |
| 9.3 ★ | A coastline breaks the trick, and a small matrix mends it: capacitance | adverb | `build_capacitance_solver` (setup) | island sea | boxes | a correction on the coast, a small matrix made once | rework, [spectraldiffx, capacitance](https://jejjohnson.github.io/spectraldiffx/demo-capacitance/) |
| 9.4 | Or guess and improve: conjugate gradients and multigrid, with the easy solve as a helper | adverb | `make_spectral_preconditioner` (setup) | island sea | boxes | conjugate gradients, multigrid, a good helper | rework, [sesmax, inversion methods](https://jejjohnson.github.io/sesmax/inversion-methods/), [spectraldiffx, comparison](https://jejjohnson.github.io/spectraldiffx/solver-comparison/) |
| 9.5 | Water you can't squeeze: the pressure that keeps it so, and flow through a strait | adjective | `MixedBCHelmholtzSolver2D` (strategy) | strait | boxes | projection, a pressure with the right walls, water through a gap | rework, [sesmax, pressure Poisson](https://jejjohnson.github.io/sesmax/pressure-poisson/), [sesmax, uneven walls](https://jejjohnson.github.io/sesmax/inhomogeneous-bcs-tutorial/), [sesmax, step 12](https://jejjohnson.github.io/sesmax/step12-cavity-flow/), [sesmax, step 13](https://jejjohnson.github.io/sesmax/step13-channel-flow/) |

(btw-ch10)=
### 10 · Elliptic solves on triangles

**Level 2 · verb.** Solve for the field that every triangle must agree on.

**ELI5.** Pull a net tight over a frame of any shape and push a finger into it. Every knot settles where the strings that hold it balance. You don't need a rectangle, and a hole in the middle of the net is just another edge. The strings aren't all equally strong, though. A string counts for more if the two triangles beside it are wide open, and there is a small rule with two angles that says how much.

**What it is.** The first notebook goes from spin to flow on a mesh with an island. The weight of each edge comes from the two angles that look at it, and the matrix this makes is the same one that finite elements give. The second solves it in two ways: factor the matrix once and use it for every step, or start from a guess and improve it. It then takes a gradient through the solve, which costs one more solve and not a walk back through all the guesses.

**The essence.** The coast is a list of corners whose value you already know.

**Objectives.** By the end of the chapter you can:

- build the Laplacian of a mesh from its angles;
- solve for the flow around an island without any repair;
- choose between a factor and an iteration;
- differentiate through a solve for the price of another one.

**Symbols.** $\mathbf{G}$ is the stiffness matrix, $(N_v, N_v)$, with one row per corner. $\mathbf{W}$ is diagonal, $(N_v, N_v)$, and holds the areas $w_v$. $\boldsymbol{\psi}$ and $\mathbf{q}$ hold the streamfunction and the potential vorticity at the corners, $(N_v,)$ each. $v'$ runs over the corners that share an edge with $v$. $\mathcal{J}$ is any number you want the gradient of, and $\boldsymbol{\lambda}$ is what that gradient looks like behind the solve, $(N_v,)$. $L_d$ is the deformation radius.

**Key equations**

- The pull of the neighbours: $[\mathbf{G} \boldsymbol{\psi}]_v = \sum_{e \ni v} \frac{1}{2} (\cot \gamma^- + \cot \gamma^+) (\psi_v - \psi_{v'})$
- From potential vorticity to flow: $\nabla^2 \psi - \psi / L_d^2 = q$ becomes $(\mathbf{G} + \mathbf{W} / L_d^2) \boldsymbol{\psi} = -\mathbf{W} \mathbf{q}$
- The coast: $\psi$ is given at its corners, and only the rest is solved for
- How much water passes: between two coasts it is the difference of their $\psi$
- The gradient: $\frac{\partial \mathcal{J}}{\partial \mathbf{q}} = -\mathbf{W} \boldsymbol{\lambda}$ with $(\mathbf{G} + \mathbf{W} / L_d^2) \boldsymbol{\lambda} = \frac{\partial \mathcal{J}}{\partial \boldsymbol{\psi}}$, the same matrix once more

**Under the hood.** `stiffness_apply` and `laplacian` from meshax use the cotangent weights. `solvers.helmholtz_operator` with `solve_helmholtz`, and `stiffness_operator` with `solve_poisson`, are the solves. They use conjugate gradients from gaussx unless you pass `HostLU`, which keeps a factor from SciPy. How the iterations work is taught in [the linear algebra series](https://jejjohnson.github.io/gaussx/tutorials/).

**Read more.** meshax: [a quasi-geostrophic model](https://jejjohnson.github.io/meshax/quasi-geostrophic/), with the time each solver takes, and [the solvers](https://jejjohnson.github.io/meshax/reference/solvers/).

**Where it breaks.** Set the streamfunction to zero on the outer coast and on the island. The solve is happy and the picture looks fine, but you have just said that no water passes between the island and the mainland, on either side of it. On a real island that value is unknown, and the circulation around the island decides it. meshax takes the value from you, so an island in a wind-driven sea needs one more equation than you wrote.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | The coast comes for free: the cotangent Laplacian, and the finite elements hiding in it | noun | `meshax.solvers.solve_helmholtz` (primitive) | island sea | triangles | weights from angles, given values on a coast, the value on an island | rework, [meshax, quasi-geostrophy](https://jejjohnson.github.io/meshax/quasi-geostrophic/) |
| 10.2 | Factor once or guess every time: two solvers, and a gradient for the price of one more solve | adverb | `meshax.HostLU` (strategy) | island sea | triangles | a stored factor, conjugate gradients, the adjoint of a solve | rework, [meshax, quasi-geostrophy](https://jejjohnson.github.io/meshax/quasi-geostrophic/) |

(btw-part-7)=
## Part VII · Which one?

*How do you choose, and how do you defend it?*

**What it is.** Every method in this series is the best one for some sea. This part runs them on the same sea, with the same start and the same ruler, and plots the error against what it cost. Then it leaves the made-up seas behind and chooses a method for a real coast.

**The essence.** There is no best method, only a best method for a question.

**Objectives.** By the end of the part you can:

- set up a comparison that is fair to both sides;
- name what each method is bad at before you run it;
- defend a choice with a plot.

(btw-ch11)=
### 11 · Side by side

**Level 2 · verb.** Compare the methods, at equal cost.

**ELI5.** Three friends race across a town: one on a bicycle, one on foot, one by bus. Who is fastest? It depends on whether there are stairs, and on whether you count the time spent waiting at the bus stop. To compare them fairly, you give them the same start, the same finish and the same watch. And then you ask what each of them was carrying.

**What it is.** The first notebook sends an eddy past an island three times: on boxes with a staircase coast, on triangles, and with waves that a small matrix has mended. It plots the error against the time on the clock. The second puts all the detail in one strait, with stretched boxes and with triangles, and counts what everyone else pays for it. The third releases the same ash as a field and as a cloud of particles. The fourth runs everything backwards, and asks whether limiters, solves and masks still give a gradient you can use. The fifth moves a field from boxes to triangles and back, and checks that nothing was lost.

**The essence.** Compare the errors at equal cost, and not at an equal number of cells.

**Objectives.** By the end of the chapter you can:

- compare methods that don't share a grid;
- plot error against cost, and read the crossing point;
- choose between a field and particles for a release;
- test a gradient through a limiter and a solve.

**Symbols.** $e$ is an error as in chapter 1, and $\phi^\star$ is the answer of a much finer run, averaged onto the grid or mesh being judged. $C$ is the cost of a run in s, $N$ is how many cells or waves it has, $N_t$ is how many steps it takes, and $\tau$ is the time that one step costs per cell, in s. $a_{cn}$ is the area that triangle $c$ shares with box $n$, in m². $\mathbf{d}$ is a direction to push the start in, $\epsilon$ is a small number, and $\mathcal{J}$ is a cost.

**Key equations**

- What a run costs: $C = N N_t \tau$, and with a step set by the smallest cell, half the spacing costs $2^3$ times as much in two dimensions
- What detail in one place costs: a thin column on a stretched grid is thin from coast to coast, and small triangles cost only where they are, but both pay in $N_t$
- Is the gradient right? $\frac{\mathcal{J}(\mathbf{x}_0 + \epsilon \mathbf{d}) - \mathcal{J}(\mathbf{x}_0 - \epsilon \mathbf{d})}{2 \epsilon} \approx \nabla \mathcal{J} \cdot \mathbf{d}$
- From boxes to triangles: $\bar{\phi}_c = \sum_n a_{cn} \phi_n / \sum_n a_{cn}$, and back with the same areas
- Nothing lost: $\sum_c w_c \bar{\phi}_c$ is the integral of the field on the boxes, as long as the boxes cover the triangles

**Under the hood.** Everything above: [`advect`](xref:api#gridax.advect) and [`build_capacitance_solver`](xref:api#gridax.solvers.build_capacitance_solver) from gridax, `advect` and `solve_helmholtz` from meshax, the filters of spectraldiffx, and [tracerax](https://jejjohnson.github.io/tracerax/) for the particles. The map between boxes and triangles waits for the code in [the list at the end](#btw-build-list).

**Read more.** The particles have a series of their own, [Go with the flow](https://jejjohnson.github.io/tracerax/tutorials/). gridax: [comparing solvers](solver_comparison.md). functax: [moving a field from one grid to another](https://jejjohnson.github.io/functax/tutorials/#fx-ch9).

**Where it breaks.** Give boxes and triangles the same number of cells, and the triangles win near the coast. Give them the same time on the clock, and it can turn around, because a box finds its neighbours in the next place in memory and a triangle has to look them up. Both plots are true. A comparison that doesn't say which one it shows isn't a comparison.

| # | Tutorial | Role | You call | Scenario | Domain | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11.1 ★ | An eddy meets an island, three times: staircase, triangles, mended waves, and error against cost | verb | `advect` (primitive) | island sea | basin with an island | boxes, triangles, waves | one reference, three methods, error against cost | new |
| 11.2 | Fine here, coarse there: what the smallest cell costs everybody else | verb | — | strait | open box | stretched boxes, triangles | detail in one place, the step it forces on all | new |
| 11.3 ★ | A field or a cloud of particles? The same release, carried both ways | verb | `advect` (primitive) | ash cloud | periodic box | boxes, particles | false mixing against sampling noise, sharp edges, far tails | new |
| 11.4 | Does the gradient survive? Limiters, solves and masks under a backward run | verb | `advect` (primitive) | ash cloud | periodic box | boxes, triangles | kinks in a limiter, smooth limiters, a gradient test | new |
| 11.5 | From boxes to triangles and back, without losing a gram | verb | — | river plume | open box | boxes, triangles | shared areas, a total that is kept, wet parts of a box | new ⚒ |

(btw-ch12)=
### 12 · On a real coast

**Level 1 · sentence.** A real coast, from its shoreline to a choice you would defend.

**ELI5.** On paper every island is round. A real coast has bays inside bays and a gap that a ferry fits through. Your tiles can't show all of it, so you have to say which gaps matter. Close the wrong one and you have made a lake out of a sea. Nobody will tell you, because the map still looks right.

**What it is.** The first notebook starts from the shoreline of the Mediterranean and ends with a choice. It builds a grid and a mesh, checks which straits are still open in each, carries a tracer through both, and writes down one page that defends the method it picks. The second sends a tsunami from the open ocean into a harbour on a single mesh, with triangles that shrink as the water gets shallow and the wave gets short.

**The essence.** Look at your straits before you look at your scheme.

**Objectives.** By the end of the chapter you can:

- go from a shoreline to a grid and to a mesh;
- check that every basin that should be connected still is;
- let the size of a triangle follow the length of a wave;
- choose a method for your own sea, and say what it will get wrong.

**Symbols.** $T$ is the period of a wave, in s, and $\lambda$ is its length, in m. $N_\lambda$ is how many triangles you want along one wave. $H(\mathbf{s})$ is the depth at the place $\mathbf{s}$. $z_b$ is the height of the seabed, and $h$ is the depth of the water, both in m.

**Key equations**

- How long the wave is: $\lambda = T \sqrt{g H}$, so a wave with a period of 10 minutes is 119 km long over 4,000 m of water and 6 km long over 10 m
- How small the triangles are: $h(\mathbf{s}) = \lambda(\mathbf{s}) / N_\lambda$, which follows the square root of the depth
- What the step does: $\Delta t \propto h / \sqrt{g H} = T / N_\lambda$, the same everywhere, so this mesh wastes no steps
- A lake at rest must stay at rest: $h + z_b$ is constant and $\mathbf{u} = 0$, over any seabed

**Under the hood.** [`Mask2D`](xref:api#gridax.Mask2D) and [`distance_to_coast`](xref:api#gridax.distance_to_coast) from gridax, `build.Graded`, `select_cells`, `clean` and `boundary_loops` from meshax. The tsunami waits for the shallow-water code in [the list at the end](#btw-build-list).

**Read more.** The same tsunami on boxes is in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/), in the chapter on shallow water and again at the end.

**Where it breaks.** Keep the triangles whose centre is in the water, and a strait that is narrower than one triangle closes. Then the cleaning step keeps the largest basin and drops the rest, so a whole sea disappears from the map. It did what you asked. Count the coastlines and the total area before and after, and make the triangles smaller where a strait is, not only where the coast is.

| # | Tutorial | Role | You call | Scenario | Method | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12.1 | Your own coast: from a shoreline to a choice you would defend | sentence | `distance_to_coast` (primitive) | Mediterranean 📍 | boxes, triangles | straits, connected basins, a one-page defence | new |
| 12.2 | A tsunami on triangles: one mesh from the open ocean to the harbour | sentence | — | tsunami | triangles | triangles that follow the wave, a lake at rest, an arrival height | new ⚒ |

(btw-left-out)=
## What this page leaves out

These subjects touch discretisation and are taught elsewhere, on purpose.

- **Taught in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/):** which equations to solve, wind and layers, whole models and long runs, and what stands in for the scales a grid can't hold.
- **Taught in [Between the samples](https://jejjohnson.github.io/functax/tutorials/):** reading a field between its points, and moving it from one grid to another.
- **Taught in the [integration series](https://jejjohnson.github.io/integrix/tutorials/):** the time-stepping schemes themselves.
- **Taught in the [linear-algebra series](https://jejjohnson.github.io/gaussx/tutorials/):** how conjugate gradients and multigrid work inside.
- **Taught in [Go with the flow](https://jejjohnson.github.io/tracerax/tutorials/):** particles in place of cells.
- **Not planned:** finite elements of higher order, discontinuous Galerkin methods, meshes that move or refine themselves during a run, cells with more than four sides, and three-dimensional meshes.

(btw-build-list)=
## What has to be built first

Three notebooks carry a ⚒, and none of them is on the core path.

| For | What is missing | Issue |
| --- | --- | --- |
| 6.3 | a correct slope in latitude, solvers that compile, and the operators for a model | [spectraldiffx#97](https://github.com/jejjohnson/spectraldiffx/issues/97), [spectraldiffx#98](https://github.com/jejjohnson/spectraldiffx/issues/98), [spectraldiffx#101](https://github.com/jejjohnson/spectraldiffx/issues/101) |
| 11.5 | a map between a grid and a mesh that keeps the total, and the public clipping it needs | [meshax#11](https://github.com/jejjohnson/meshax/issues/11), [functax#231](https://github.com/jejjohnson/functax/issues/231) |
| 12.2 | shallow water on triangles that leaves a lake at rest alone | [meshax#12](https://github.com/jejjohnson/meshax/issues/12) |

Two limits of today's meshax shape the rest. Its meshes can't be periodic, so the periodic scenarios (1.2, 1.3, 5.3, 8.2 and 11.4) put the triangles in a larger closed box and stop before anything reaches the wall. And it carries tracers and solves for a flow, but has no free surface, so no other notebook sends a wave across triangles.

(btw-written)=
## Where the written pages go

The sidebar follows these contents: every notebook sits under the part and chapter it covers, with the number of its row, and a chapter without a notebook yet is only listed here. The ocean models and the notebooks with other libraries are under "Examples outside the series".

The theory pages and guides stay where they are, because they hold the derivations. The series takes over the notebooks below.

| Written page | Goes into |
| --- | --- |
| gridax: [advection in 1-D](notebooks/advection_1d_schemes.ipynb), [rotation](notebooks/advection_2d_rotation.ipynb), [with a coast](notebooks/advection_2d_masked.ipynb), [masks](notebooks/demo_masks.ipynb) | 2.3, 7.1, 7.2, 7.3 |
| meshax: [the quickstart](https://jejjohnson.github.io/meshax/quickstart/), [a quasi-geostrophic model](https://jejjohnson.github.io/meshax/quasi-geostrophic/) | 4.1, 4.2, 8.1, 10.1, 10.2 |
| spectraldiffx: [solitons](https://jejjohnson.github.io/spectraldiffx/kdv/), [products](https://jejjohnson.github.io/spectraldiffx/pseudospectral-part2/), [grid against waves](https://jejjohnson.github.io/spectraldiffx/ps-vs-fd2-eigenvalues/) | 3.1, 6.1 |
| spectraldiffx: [elliptic solvers](https://jejjohnson.github.io/spectraldiffx/demo-elliptic-solvers/), [walls and waves](https://jejjohnson.github.io/spectraldiffx/eigenfunction-gallery/), [mixed walls](https://jejjohnson.github.io/spectraldiffx/mixed-bc-solvers/), [capacitance](https://jejjohnson.github.io/spectraldiffx/demo-capacitance/), [comparison](https://jejjohnson.github.io/spectraldiffx/solver-comparison/) | 9.2, 9.3, 9.4 |
| sesmax: [the C-grid and boundary conditions](https://jejjohnson.github.io/sesmax/cgrid-and-boundaries/) | 2.2 |
| sesmax: steps to Navier–Stokes [2](https://jejjohnson.github.io/sesmax/step02-nonlinear-convection-1d/), [5](https://jejjohnson.github.io/sesmax/step05-linear-convection-2d/), [6](https://jejjohnson.github.io/sesmax/step06-nonlinear-convection-2d/), [7](https://jejjohnson.github.io/sesmax/step07-diffusion-2d/) | 7.1, 7.2, 7.4 |
| sesmax: steps [9](https://jejjohnson.github.io/sesmax/step09-laplace-2d/), [10](https://jejjohnson.github.io/sesmax/step10-poisson-2d/), [11](https://jejjohnson.github.io/sesmax/step11-helmholtz-2d/), [12](https://jejjohnson.github.io/sesmax/step12-cavity-flow/), [13](https://jejjohnson.github.io/sesmax/step13-channel-flow/) | 9.1, 9.2, 9.5 |
| sesmax: [inversion methods](https://jejjohnson.github.io/sesmax/inversion-methods/), [streamfunction](https://jejjohnson.github.io/sesmax/streamfunction-inversion/), [screening](https://jejjohnson.github.io/sesmax/helmholtz-screening/), [pressure Poisson](https://jejjohnson.github.io/sesmax/pressure-poisson/), [uneven walls](https://jejjohnson.github.io/sesmax/inhomogeneous-bcs-tutorial/) | 9.1, 9.4, 9.5 |

The ocean models of gridax and spectraldiffx (shallow water, quasi-geostrophy, turbulence) go to [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/).
