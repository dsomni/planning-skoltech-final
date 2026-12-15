#import "@preview/algorithmic:1.0.7"
#import algorithmic: algorithm-figure, style-algorithm
#import algorithmic: *

#set page(paper: "a4", margin: (x: 2.1cm, y: 2.0cm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: false, leading: 0.65em)
#set heading(numbering: "1.1")
#show heading: set block(above: 1.1em, below: 0.55em)
#set table(stroke: 0.4pt + luma(190), inset: 4pt)
#show table: set par(justify: false, leading: 0.45em)
#show table: set text(size: 9pt)
#show figure.caption: set text(size: 9pt)
#set figure(gap: 0.5em)

// The algorithmic package renders these as pseudocode blocks and adds the
// surrounding three rules, line numbers, and structural keywords such as
// "function ... end".  The show rule must be installed before the first
// algorithm-figure call.
#show: style-algorithm

// Colour legend used in the pseudocode figure: blue marks the published
// expression that is replaced, red marks a changed or new line in the patch.
#let pub = text.with(fill: rgb("#1f5fb0"))
#let chg = text.with(fill: rgb("#b3261e"))
#let keep = text.with(fill: rgb("#1b7f3a"))

// The package has no repeat/until construct.  This tiny wrapper adds one while
// keeping the package's indentation machinery and line numbering.
#let RepeatUntil(cond, ..body) = (
  strong("repeat"),
  (change-indent: 2, body: body.pos()),
  (strong("until") + " " + cond,),
)

// Anonymous function and if wrappers used for the full Algorithm 1 figure.
// They use the package's own indentation machinery but omit the package's
// closing "end" lines, so the printed line numbers can match the paper.
#let IfNoEnd(cond, ..body) = iflike(kw1: "if", kw2: "then", kw3: "", cond, ..body)
#let FunctionNoEnd(name, args, ..body) = iflike(
  kw1: "function",
  kw2: "",
  kw3: "",
  (smallcaps(name) + $(#args.join(", "))$),
  ..body,
)

// Sequential content lines of the full Algorithm 1: paper lines 1-29, the
// extra exact-cost line labelled "our", then paper lines 30-47.
#let aorrtc-line-numbers = range(1, 30).map(str) + ("our",) + range(30, 48).map(str)

// ---------------------------------------------------------------------------
// Small table helpers.  Tables are read from the CSV files copied into figs/,
// so the numbers in the report cannot drift from the source tables.
// ---------------------------------------------------------------------------
#let fmt(x, digits) = {
  if x == "nan" or x == "" { "-" } else { str(calc.round(float(x), digits: digits)) }
}

#let comma-int(x) = {
  let s = str(int(calc.round(float(x))))
  let n = s.len()
  let out = ""
  for i in range(n) {
    if i > 0 and calc.rem(n - i, 3) == 0 { out += "," }
    out += s.at(i)
  }
  out
}

#let row-for(data, label) = data.slice(1).find(r => r.at(0) == label)

#let min-value(rows, index) = {
  let values = rows.map(row => row.at(index)).filter(value => value != "" and value != "nan").map(value => float(value))
  if values.len() == 0 { none } else { values.sorted().first() }
}

#let cell-fmt(row, index, best) = {
  let value = row.at(index)
  if value == "" or value == "nan" {
    fmt(value, 3)
  } else if best != none and calc.abs(float(value) - best) < 1e-9 {
    strong(fmt(value, 3))
  } else {
    fmt(value, 3)
  }
}

#let quality-table(path, labels, caption) = {
  let data = csv(path)
  let rows = labels.map(label => {
    let r = row-for(data, label)
    (label, r.at(1), r.at(2), r.at(6), r.at(8))
  })
  let best = min-value(rows, 3)
  let best-space = min-value(rows, 4)
  figure(
    table(
      columns: (auto, auto, auto, auto),
      align: (left, center, center, center),
      table.header([*Setup*], [*Solved / runs*], [*Median true $c$*], [*Median space length*]),
      ..rows
        .map(row => (
          [#row.at(0)],
          [#row.at(2) / #row.at(1)],
          cell-fmt(row, 3, best),
          cell-fmt(row, 4, best-space),
        ))
        .flatten(),
    ),
    caption: caption,
    placement: none,
  )
}

#let counts-table(path, labels, caption) = {
  let data = csv(path)
  let rows = labels.map(label => {
    let r = row-for(data, label)
    (label, r.at(1), r.at(3), r.at(5))
  })
  let min-cheap = rows.map(row => float(row.at(1))).sorted().first()
  let min-true = rows.map(row => float(row.at(2))).sorted().first()
  let min-nodes = rows.map(row => float(row.at(3))).sorted().first()
  figure(
    table(
      columns: (auto, auto, auto, auto),
      align: (left, center, center, center),
      table.header([*Setup*], [*$hat(c)$ calls*], [*True $c$ calls*], [*Integral nodes*]),
      ..rows
        .map(row => (
          [#row.at(0)],
          if calc.abs(float(row.at(1)) - min-cheap) < 1e-9 { strong(comma-int(row.at(1))) } else {
            comma-int(row.at(1))
          },
          if calc.abs(float(row.at(2)) - min-true) < 1e-9 { strong(comma-int(row.at(2))) } else {
            comma-int(row.at(2))
          },
          if calc.abs(float(row.at(3)) - min-nodes) < 1e-9 { strong(comma-int(row.at(3))) } else {
            comma-int(row.at(3))
          },
        ))
        .flatten(),
    ),
    caption: caption,
    placement: none,
  )
}

#let path-grid(prefix, labels, cols: 3) = grid(
  columns: (1fr,) * cols,
  gutter: 3pt,
  ..labels.map(label => image(prefix + label + ".png", width: 100%)),
)

#let assumption(n, title, body) = block(
  inset: (x: 1em, y: 0.7em),
  stroke: (left: 1.5pt + luma(120)),
  width: 100%,
)[#strong[Assumption #n] (#title). #body]

// ===========================================================================
// Title
// ===========================================================================

#align(center)[
  #text(size: 1.6em, weight: "bold")[AORRTC with terrain, rotation and end-effector costs]
  #v(0.25em)
  #text(size: 1.08em)[The accounting gap, the planner setups, and experiments on Moonwalker, SE(2) piano and Panda]
  #v(0.8em)
  #text(size: 0.96em)[Dmitry]
  #v(0.15em)
  #text(size: 0.9em)[Planning Algorithms · Skoltech · Fall 2026]
]

#v(1.0em)

= The accounting gap and its patch
<gap>

Let $c(a,b)$ be the true cost of the motion from $a$ to $b$ and let
$hat(c)(a,b) <= c(a,b)$ be a cheap admissible lower bound. For a vertex $x$ in
tree $T$, let $g_T(x)$ be the stored cost-to-come. The paper's prose defines
$g_T(x_"new") = g_T(x_p) + c(x_p, x_"new")$, but Algorithm 1 line 29 charges
$ c_"new" arrow.l g_T(x_p) + hat(c)(x_p, x_"new"). $
Thus the stored cost is an optimistic lower estimate. It is not mere
bookkeeping: $c_"new"$ sets the upper end of the sampled budget on line 30, the
stored cost gives the remaining budget on line 38, and the parent-resampling
loop (lines 27--32) compares trial parents by stored cost.

For example, let $g_T(x_p)=4$, $hat(c)(x_p,x_"new")=3$ and
$c(x_p,x_"new")=6$. Line 29 stores 7 while the true cost-to-come is 10. A second
edge with $hat(c)=2$ and $c=5$ gives stored 9 versus true 15. The search can
therefore pass a bound using a coordinate that the true path does not satisfy.

The authors' experiments do not show this because their MotionBenchMaker
benchmarks and VAMP/OMPL path-length code use path length, where $hat(c)=c$.
Line 29 is then exact. The gap matters for the terrain, rotation-weighted SE(2)
and end-effector objectives here, where $hat(c)<c$.

== Pseudocode <patch>

Algorithm 1 below reproduces the paper's Algorithm 1. Blue is the published
line 29; red is our exact-cost line 29; all other lines are unchanged. The red
line is labelled `our:`.

#algorithm-figure(
  "AORRTC (Wilson et al., Algorithm 1). Blue: published line 29. Red: the exact-cost line 29 used by AORRTC*. All other lines are unchanged.",
  line-numbers-format: x => {
    let label = aorrtc-line-numbers.at(x - 1)
    if label == "our" { chg[our:] } else { [#label:] }
  },
  {
    import algorithmic: *
    FunctionNoEnd("aorrtc", (), {
      Line([$sigma_0 arrow.l "simplify"("rrt-connect"(infinity))$])
      Line([$sigma_"best" arrow.l sigma_0 ; c_"min" arrow.l c(sigma_0)$])
      RepeatUntil($"stop"$, {
        Line([$sigma_i arrow.l "simplify"("rrt-connect"(c_"min"))$])
        IfNoEnd($sigma_i != emptyset$, {
          Line([$sigma_"best" arrow.l sigma_i$])
          Line([$c_"min" arrow.l c(sigma_i)$])
        })
      })
      Return($sigma_"best"$)
    })
    FunctionNoEnd("rrt-connect", ($c_"max"$,), {
      Line([$V_a arrow.l {(x_"start", 0)}$ ; $E_a arrow.l emptyset$ ; $T_a := {V_a, E_a}$])
      Line([$V_b arrow.l {(x_"goal", 0)}$ ; $E_b arrow.l emptyset$ ; $T_b := {V_b, E_b}$])
      RepeatUntil($"timeout"$, {
        Line([$x_"rand" tilde accent(X, hat)_f$])
        Line([$c_"rand" tilde U((hat(g)_(T_a) (x_"rand"), c_"max" - hat(h)_(T_a) (x_"rand")))$])
        Line([$x_"near" arrow.l "nearest"(T_a, x_"rand", c_"rand")$])
        Line([$x_"new" arrow.l "steer"(x_"near", x_"rand")$])
        IfNoEnd($"validate"(x_"near", x_"new")$, {
          Line([$c_"new" arrow.l "extend"(T_a, x_"near", x_"new")$])
          IfNoEnd($"connect"(T_b, x_"new", c_"new")$, {
            Line([$"return" "path"(T_a, T_b)$])
          })
        })
        Line([$"swap"(T_a, T_b)$])
      })
      Return($emptyset$)
    })
    FunctionNoEnd("extend", ($T$, $x_"near"$, $x_"new"$), {
      RepeatUntil($x_"near" equiv x_p or not "validate"(x_"near", x_"new")$, {
        Line([$x_p arrow.l x_"near"$])
        Line([#pub[$c_"new" arrow.l g_T (x_p) + hat(c)(x_p, x_"new")$]])
        Line([#chg[$c_"new" arrow.l g_T (x_p) + c(x_p, x_"new")$]])
        Line([$c_"rand" tilde U((hat(g)_T (x_"new"), c_"new"))$])
        Line([$x_"near" arrow.l "nearest"(T, x_"new", c_"rand")$])
      })
      Line([$E^+ arrow.l (x_p, x_"new")$])
      Line([$V^+ arrow.l (x_"new", c_"new")$])
      Return($c_"new"$)
    })
    FunctionNoEnd("connect", ($T_b$, $x$, $c$), {
      RepeatUntil($x_"new" equiv x or not "validate"(x_"near", x_"new")$, {
        Line([$x_"near" arrow.l "nearest"(T_b, x, c_"max" - c)$])
        Line([$x_"new" arrow.l "steer"(x_"near", x)$])
        IfNoEnd($"validate"(x_"near", x_"new")$, {
          Line([$"extend"(T_b, x_"near", x_"new")$])
        })
      })
      Return($"validate"(x_"near", x_"new")$)
    })
    FunctionNoEnd("nearest", ($T$, $x$, $c$), {
      Line([$x_"near" arrow.l$])
      Line([$arg min_(v in V_T : c_v + hat(c)(x_v, x) < c) w_x ||x - x_v||^2 + w_c |c - c_v|^2$])
      Return($x_"near"$)
    })
  },
)

== Where the estimator and true cost are used

- Line 16 samples a budget in
  $(hat(g)_(T_a)(x_"rand"), c_"max" - hat(h)_(T_a)(x_"rand"))$. This uses the
  admissible lower bounds; it is safe because $hat(g) <= g$ and $hat(h) <= h$.
- Line 29 stores the edge cost. Using $hat(c)$ here is not safe when
  $hat(c) != c$: it produces the optimistic cost-to-come above. Using $c$ is the
  objective and makes the stored value exact. Line 29 is inside the
  parent-resampling loop (lines 27--32), so after the change that loop also uses
  true costs.
- Line 30 uses $c_"new"$ as the upper end of the random budget. With the exact
  $c_"new"$ on line 29 it is consistent; with $hat(c)$ it inherits the optimism.
- Line 38 uses $c_"max" - c$ in the connection call, where $c$ is the stored
  cost. After the patch this is the true cost, so the residual budget is
  correct; with $hat(c)$ it is optimistic.
- Line 46 filters candidates with $g_T(v) + hat(c)(x_v,x) < c$. Using the cheap
  lower bound as a *filter* is safe: it cannot discard an edge whose true cost
  fits the bound. Using the same $hat(c)$ as the stored cost on line 29 is the
  error.
- Lines 2--3 and 5--8 score complete paths with $c$; this is the true objective
  and is unchanged. Lines 33--35 store and return the value produced by line 29.

== Assumptions

#assumption(1, "Additive, non-negative scalar cost, determined by the state and motion")[
  $ c(sigma) = sum_i c(e_i), quad c(e) >= 0. $
  For fixed states and chosen motion the edge cost is fixed; if the cost depends
  on history, the history must be part of the state. The path cost is the sum of
  the edge costs and is monotone in each edge.
]

#assumption(2, "Reversible, symmetric motions")[
  $ c(a,b) = c(b,a), quad "valid"(a,b) = "valid"(b,a). $
  This makes the bidirectional sum $g_a(x)+g_b(x)$ and the root-to-root
  estimates well defined.
]

The remaining conditions — Lipschitz continuous cost and dynamics, admissible
lower bounds $hat(c), hat(g), hat(h)$, and accurate integration — are assumed by
the authors. The patch only replaces the charged cost $hat(c)$ by $c$ and keeps
the admissible filter; it adds no new assumption, so it does not invalidate the
authors' a.s.a.o. argument. We rely on that argument and do not reprove it.
The implementation uses fixed Gauss--Legendre quadrature; this is a numerical
approximation with a reported node count, not a new theoretical assumption.

// ===========================================================================
// 2. Setups and method
// ===========================================================================

= Experimental setups
<setups>

== The five planner setups

The cost experiments use the following setups. The Python AORRTC variants
(`AORRTC-r`, `AORRTC-rs`, `AORRTC*`) share one implementation of the search and
differ only in the two cost decisions listed below. The Python `RRT-Connect` is
a separate satisficing planner, and the OMPL reference is a separate
implementation.

#figure(
  table(
    columns: (auto, auto, auto, auto, 1.35fr),
    align: (left, left, left, left, left),
    table.header([*Setup*], [*Implementation*], [*Stored cost $G$*], [*Edge estimator*], [*Role*]),
    [AORRTC-i],
    [OMPL, stock],
    [path length],
    [path length],
    [Path-length reference. No OMPL source changes; the adapter exposes only the final path, so it records one event.],

    [AORRTC-r],
    [Python],
    [$G + hat(c)$],
    [$hat(c)$],
    [Published-pseudocode accounting. Complete paths are scored with the true objective, but the stored cost is $hat(c)$. It violates the a.s.a.o. guarantee when $hat(c)<c$; included as an empirical baseline.],

    [AORRTC-rs],
    [Python],
    [$G + c$],
    [$c$ (exact)],
    [Correct accounting with an exact estimator. Every filter call is an exact cost evaluation; the control for estimator cost.],

    [AORRTC\*],
    [Python],
    [$G + c$],
    [$hat(c)$ (cheap)],
    [Exact accounting with the cheap admissible filter. The patched planner from the terrain proposal.],

    [RRT-Connect],
    [Python],
    [$G + c$],
    [no cost budget],
    [Satisficing reference. Uses the true objective for accounting and shortcutting but has no cost-bounded refinement.],
  ),
  caption: [Planner setups used in the cost experiments.  All Python variants use `range = 0.5`; the OMPL reference uses range 0.5 as well.  The reference OMPL implementation is not instrumented for the work counters.],
  placement: none,
)

`AORRTC-r` is *not a theoretically valid a.s.a.o. variant*: by storing
$hat(c)$ on line 29 it violates the authors' cost-accounting condition whenever
$hat(c)<c$. It is kept as an empirical baseline because such a variant can still
produce good paths in practice; its results are not evidence of the guarantee.

The key comparisons are:

- *AORRTC-r versus AORRTC\*.* Both use the same cheap estimator, but `AORRTC-r`
  stores $hat(c)$ and `AORRTC*` stores $c$. The difference isolates the
  accounting gap.
- *AORRTC\* versus AORRTC-rs.* Both store exact costs, but one filters with
  $hat(c)$ and the other with $c$. The difference isolates the cost of the cheap
  filter, both in exact-edge calls and in search behaviour.
- *AORRTC\* versus AORRTC-i.* The OMPL AORRTC reference optimises path length;
  on a non-length objective its returned path is rescored with the true
  objective but was not searched for it. The comparison shows what ignoring the
  objective costs.
- *AORRTC\* versus RRT-Connect.* The Python RRT-Connect has no cost-bounded
  refinement. The comparison shows what the anytime search adds over a fast
  feasible path.

The OMPL reference is deliberately kept separate. OMPL's internal cost calls
are not exposed by the adapter, so its work counts are not comparable to the
Python counters. The OMPL AORRTC reference records one solution event when OMPL
returns, not a per-improvement anytime trace.

== Protocol, budgets and validation

The experiments were run through the shared `RunStore`/`run_experiment`
harness. Each run is one planner, one task and one seed. The three cost
notebooks use seeds 0, 1 and 2 and a wall-clock budget of 10 s for Moonwalker
and piano, and 12 s for Panda. These are integration-pilot budgets and sample
sizes (three seeds), not the 20+ seeds recommended by the experiment protocol
for a final comparison. Every accepted path is independently re-validated and
re-costed by `planbench.core.validate`; paths that fail validation are excluded
from cost statistics and flagged in the raw tables.

The cost-vs-time plots use the all-trial median with interquartile bands over
the three seeds; a run without a solution at time $t$ stays in the sample with
infinite cost. The OMPL AORRTC single event is marked with a star at the budget
line even when its recorded time slightly exceeds the budget, because the
adapter can only obtain the final path when OMPL returns.

== What the work counters mean

The raw tables count cheap $hat(c)$ calls (including every candidate in a
vectorised filter), true $c$ calls (including path scoring, simplification and
exact checks), and integral nodes (64 per terrain edge, 16 per end-effector
edge). `total` is the whole budget; `best` is the snapshot at the final best
solution. `AORRTC-rs` reports zero cheap calls because its estimator *is* the
exact cost, while `AORRTC*`'s many cheap calls are the vectorised filter. The
intended comparison is therefore the number of expensive evaluations. In the
tables the minimum value of each metric column is bold. The cost-accounting
figures plot the whole-budget column.

// ===========================================================================
// 3. Moonwalker
// ===========================================================================

= Moonwalker: terrain cost on a height field
<moonwalker>

== Task, maps and state space

The Moonwalker task is a 2-D point robot on a bounded height field
$z = H(x, y)$. The configuration is the horizontal position
$q = (x, y) in [0, 10]^2$; the robot does not have an orientation. The height is
a sum of rotated anisotropic Gaussian hills

$ H(x, y) = sum_i A_i exp(-(u_i / w_(x,i))^2 - (v_i / w_(y,i))^2), $

where $(u_i, v_i)$ are the coordinates after rotating $(x - x_i, y - y_i)$ by
the hill's rotation. Circular obstacles are forbidden disks in plan view. The
start is $(0.5, 0.5)$ and the goal is $(9.5, 9.5)$ on all three maps. The saved
map bundles are:

- `data/moonwalker/mountain/map.json`: 1 hill and 1 circular obstacle;
- `data/moonwalker/serpentine/map.json`: 4 hills and 5 circular obstacles;
- `data/moonwalker/labyrinth/map.json`: 7 hills and 10 circular obstacles.

#figure(
  grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 6pt,
    image("figs/map_moonwalker_mountain.png", width: 100%),
    image("figs/map_moonwalker_serpentine.png", width: 100%),
    image("figs/map_moonwalker_labyrinth.png", width: 100%),
  ),
  caption: [Moonwalker maps: `mountain` (left), `serpentine` (middle) and `labyrinth` (right).  Shading is height, gray disks are obstacles, green is the start and red the goal.  The interactive 3-D surfaces are saved in `data/moonwalker/<name>/3d.html`; the map constructors are in `notebooks/001_moonwalker_construct.ipynb`.],
  placement: none,
)

The state space is a bounded 2-D plane. `range = 0.5` means that one tree
extension moves at most 0.5 in Euclidean distance toward the target; the
steering function truncates the straight interpolation at that distance. Motion
validity between two states is checked analytically: the domain is convex, so a
straight segment stays inside it iff both endpoints do, and the distance from
each obstacle centre to the segment is compared with the obstacle radius. The
default `motion_resolution = 0.05` is not used by this exact segment check.

The maps are more demanding than the single-hill proposal benchmark. The
`mountain` map has one hill at the centre with a small circular obstacle at its
peak; `serpentine` alternates elongated hills and obstacles; and `labyrinth`
combines seven hills with ten obstacles. The three previews in
Figure 1 are the same images saved by the map constructor next to each
`map.json`.

== Cost and estimator

The true edge cost is the length of the straight planar segment lifted onto the
surface:

$ c(a, b) = integral_0^1 sqrt(||d||_2^2 + (nabla H(q(t)) dot d)^2) dif t, $
$ q(t) = a + t d, quad d = b - a. $

The cheap estimator is the horizontal distance:

$ hat(c)(a, b) = ||d||_2. $

*Admissibility.* For every $t$, the integrand satisfies
$sqrt(||d||^2 + (nabla H dot d)^2) >= ||d||$. Integrating over $t in [0, 1]$
gives $c(a, b) >= ||d|| = hat(c)(a, b)$. The planar heuristic is also an
admissible cost-to-go lower bound: for any path, the sum of planar edge lengths
is at least the straight-line distance between its endpoints by the triangle
inequality. Thus both the line-46 filter and the $hat(g)$/$hat(h)$ bounds are
valid for this objective.

*Implementation.* The integral is approximated with 64-point Gauss--Legendre
quadrature. If $(xi_i, omega_i)$ are the nodes and weights on $[-1, 1]$ and
$t_i = (xi_i + 1) / 2$, then

$
  integral_0^1 sqrt(||d||^2 + (nabla H(a + t d) dot d)^2) dif t
  approx sum_(i=1)^64 omega_i/2 sqrt(||d||^2 + (nabla H(a + t_i d) dot d)^2).
$

The nodes and weights are precomputed once; the gradient of the summed Gaussian
hills is analytic (each hill is differentiated analytically and the gradients
are summed), so no finite-difference error is introduced. Each exact edge call
adds 64 to `integral_evals`. The objective's `edge_cost_bound` and `heuristic`
return the Euclidean distance. The planner uses `Objective.heuristic` for the
cost-to-go bound rather than the configuration metric; for this objective they
coincide.

The height field and gradient are smooth on the compact domain, satisfying the
regularity assumption of the proposal. The quadrature order is fixed at 64 and
is recorded in the run's objective configuration. We did not add an adaptive
error certificate; the report treats the 64-node rule as the experimental
objective, consistent with the proposal's caveat about integration accuracy.

== Results

The raw quality tables are `results/frozen/moonwalker_cost_<map>/quality.csv`;
the work counts are `total_counts.csv` and `best_counts.csv` in the same
directories. The plots are in the same directories and copied to `figs/`.
Unless stated otherwise, values are medians over the three seeds at the budget.
The quality tables below keep the columns that answer the main question: the
median true surface cost and the median planar path length (the minimum in each
column is bold). The full columns are in the CSV files.

=== `mountain`

#quality-table(
  "figs/tables/moonwalker_mountain_quality.csv",
  ("AORRTC-i", "AORRTC-r", "AORRTC-rs", "AORRTC*", "RRT-Connect"),
  [Quality summary for `mountain` at 10 s and three seeds.  Source: `results/frozen/moonwalker_cost_mountain/quality.csv`.],
) <qmountain>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figs/moonwalker_mountain_anytime_terrain.png", width: 100%),
    image("figs/moonwalker_mountain_anytime_planar.png", width: 100%),
  ),
  caption: [`mountain` cost-over-time curves. Left: true surface cost (the objective). Right: planar path length (the configuration-space metric). Shaded bands are interquartile ranges over three seeds; stars are the single OMPL AORRTC event at the budget line. Source: `results/frozen/moonwalker_cost_mountain/`.],
  placement: none,
)

#counts-table(
  "figs/tables/moonwalker_mountain_total_counts.csv",
  ("AORRTC-rs", "AORRTC*"),
  [Whole-budget work on `mountain`, mean over three seeds.  `AORRTC*` uses far fewer true calls and integral nodes than `AORRTC-rs`.  Source: `results/frozen/moonwalker_cost_mountain/total_counts.csv`.],
) <cmountain>

#figure(
  image("figs/moonwalker_mountain_cost_accounting.png", width: 85%),
  caption: [`mountain` cost-accounting work for `AORRTC-rs` and `AORRTC*` over the whole budget (mean ± sample std over three seeds). Source: `results/frozen/moonwalker_cost_mountain/cost_accounting.png`.],
  placement: none,
)


#figure(
  path-grid("figs/moonwalker_mountain_path_", ("aorrtc_i", "aorrtc_r", "aorrtc_rs", "aorrtc_star", "rrt_connect")),
  caption: [`mountain` best paths for all five setups: top row `AORRTC-i`, `AORRTC-r`, `AORRTC-rs`; bottom row `AORRTC*`, `RRT-Connect`.  Full set and GIFs: `results/frozen/moonwalker_cost_mountain/paths/`.],
  placement: none,
)

`AORRTC-i` solves `mountain` 3/3, with median true cost 14.494 and planar
length 12.735. The shortest planar paths are `AORRTC-i` (12.735), `RRT-Connect`
(12.763) and `AORRTC-r` (12.763), but they have higher surface costs (14.494,
14.393 and 14.393). `AORRTC*` takes a longer planar path (13.281) and obtains
the lowest median surface cost (13.641). `AORRTC-rs` is almost tied (13.652) but
spends 332,911 true edge calls and 21.3 million integral nodes over the budget;
`AORRTC*` spends 54,523 and 3.49 million, about 6.1 times fewer expensive
evaluations.

=== `serpentine`

#quality-table(
  "figs/tables/moonwalker_serpentine_quality.csv",
  ("AORRTC-i", "AORRTC-r", "AORRTC-rs", "AORRTC*", "RRT-Connect"),
  [Quality summary for `serpentine` at 10 s and three seeds.  Source: `results/frozen/moonwalker_cost_serpentine/quality.csv`.],
) <qserpentine>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figs/moonwalker_serpentine_anytime_terrain.png", width: 100%),
    image("figs/moonwalker_serpentine_anytime_planar.png", width: 100%),
  ),
  caption: [`serpentine` cost-over-time curves: true surface cost (left) and planar path length (right).  Source: `results/frozen/moonwalker_cost_serpentine/`.],
  placement: none,
)

#counts-table(
  "figs/tables/moonwalker_serpentine_total_counts.csv",
  ("AORRTC-rs", "AORRTC*"),
  [Whole-budget work on `serpentine`, mean over three seeds.  Source: `results/frozen/moonwalker_cost_serpentine/total_counts.csv`.],
) <cserpentine>

#figure(
  image("figs/moonwalker_serpentine_cost_accounting.png", width: 85%),
  caption: [`serpentine` cost-accounting work for `AORRTC-rs` and `AORRTC*` over the whole budget (mean ± sample std over three seeds). Source: `results/frozen/moonwalker_cost_serpentine/cost_accounting.png`.],
  placement: none,
)


#figure(
  path-grid("figs/moonwalker_serpentine_path_", ("aorrtc_i", "aorrtc_r", "aorrtc_rs", "aorrtc_star", "rrt_connect")),
  caption: [`serpentine` best paths for all five setups: top row `AORRTC-i`, `AORRTC-r`, `AORRTC-rs`; bottom row `AORRTC*`, `RRT-Connect`.  Full set and GIFs: `results/frozen/moonwalker_cost_serpentine/paths/`.],
  placement: none,
)

On `serpentine` the same pattern is stronger. `AORRTC*` has the lowest median
surface cost (14.408) and the lowest best cost of all five setups (14.401 at the
best event), while `AORRTC-r` is 15.815 and the path-length `AORRTC-i` is
16.015. The planar lengths go in the opposite order: `AORRTC-i` 12.755,
`AORRTC-r` 12.771, `RRT-Connect` 12.782 versus `AORRTC*` 13.870. The integrated
cost is therefore not a monotone function of planar length. `AORRTC*` and
`AORRTC-rs` are again close in objective cost (14.408 vs 14.534); over the
budget, `AORRTC*` uses 35,649 true calls and 2.28 million integral nodes versus
147,073 and 9.41 million for `AORRTC-rs`.

=== `labyrinth`

#quality-table(
  "figs/tables/moonwalker_labyrinth_quality.csv",
  ("AORRTC-i", "AORRTC-r", "AORRTC-rs", "AORRTC*", "RRT-Connect"),
  [Quality summary for `labyrinth` at 10 s and three seeds.  Source: `results/frozen/moonwalker_cost_labyrinth/quality.csv`.],
) <qlabyrinth>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figs/moonwalker_labyrinth_anytime_terrain.png", width: 100%),
    image("figs/moonwalker_labyrinth_anytime_planar.png", width: 100%),
  ),
  caption: [`labyrinth` cost-over-time curves: true surface cost (left) and planar path length (right).  Source: `results/frozen/moonwalker_cost_labyrinth/`.],
  placement: none,
)

#counts-table(
  "figs/tables/moonwalker_labyrinth_total_counts.csv",
  ("AORRTC-rs", "AORRTC*"),
  [Whole-budget work on `labyrinth`, mean over three seeds.  Source: `results/frozen/moonwalker_cost_labyrinth/total_counts.csv`.],
) <clabyrinth>

#figure(
  image("figs/moonwalker_labyrinth_cost_accounting.png", width: 85%),
  caption: [`labyrinth` cost-accounting work for `AORRTC-rs` and `AORRTC*` over the whole budget (mean ± sample std over three seeds). Source: `results/frozen/moonwalker_cost_labyrinth/cost_accounting.png`.],
  placement: none,
)


#figure(
  path-grid("figs/moonwalker_labyrinth_path_", ("aorrtc_i", "aorrtc_r", "aorrtc_rs", "aorrtc_star", "rrt_connect")),
  caption: [`labyrinth` best paths for all five setups: top row `AORRTC-i`, `AORRTC-r`, `AORRTC-rs`; bottom row `AORRTC*`, `RRT-Connect`.  Full set and GIFs: `results/frozen/moonwalker_cost_labyrinth/paths/`.],
  placement: none,
)

`labyrinth` shows the largest separation in the pilot. The true-cost medians are
14.492 (`AORRTC*`), 14.758 (`AORRTC-rs`), 16.797 (`AORRTC-r`), 17.289
(`RRT-Connect`) and 17.307 (`AORRTC-i`). The gap between `AORRTC*` and
`AORRTC-r` is about 2.3 cost units, and `AORRTC*` has the lowest best cost as
well. The planar lengths are again reversed: `AORRTC*` uses 13.568 versus 12.757
for `AORRTC-i` and 12.811 for `RRT-Connect`. This map thus reproduces the
intended trade: a slightly longer horizontal route that stays off the steep parts
of seven hills.

*Conclusion for Moonwalker.*
- `AORRTC*` has the lowest median and best true surface cost on all three maps.
- It uses far fewer exact edge/integral evaluations than `AORRTC-rs` over the
  whole budget.
- `AORRTC-r` is consistently worse in true cost. This is the expected signature
  of charging $hat(c)$; it also violates a.s.a.o., so its numbers are only an
  empirical baseline.
- `AORRTC-i` and `RRT-Connect` take shorter planar paths but have higher surface
  cost.
- These are three-seed pilot observations, not statistically resolved
  differences; the ordering is consistent across the three maps.

// ===========================================================================
// 4. Piano
// ===========================================================================

= SE(2) piano: rotation-weighted cost
<piano>

== Task, map and state space

The piano task is a rigid rectangle of size 1.2 m by 0.6 m moving in a
10 m by 10 m planar arena. The configuration is $q = (x, y, theta)$ with
$theta$ on a circle. The rectangle's half-diagonal is
$r = 1/2 sqrt(1.2^2 + 0.6^2) approx 0.6708$ m. The configuration-space metric
is

$ d_Q(a, b) = sqrt((x_b - x_a)^2 + (y_b - y_a)^2 + (r Delta theta_"wrap")^2), $

with the angular difference wrapped to $[-pi, pi)$. Translation is linear and
rotation follows the shortest angular arc, so 179° to -179° is a 2° motion.
`range = 0.5` is a limit in this metric; when translation is zero, one steering
step can rotate by at most $0.5 / r approx 0.745$ rad (about 42.7°).

#figure(
  image("figs/map_piano_slalom.png", width: 55%),
  caption: [The `slalom` map.  Four black rectangles are the wall segments; the
    green rectangle is the start pose and the red rectangle the goal pose.  The
    two offset partial walls each leave a 1.1 m door, narrower than the 1.2 m long
    side of the rectangle, so the door route requires rotation.  The bypass
    around the wall ends is translation-only and longer.  Source:
    `data/piano/slalom/map.json` and `data/piano/slalom/2d.png`; the constructor
    is `notebooks/002_piano_construct.ipynb`.],
  placement: none,
)

The saved map is `data/piano/slalom/map.json`. The lower wall is split at
$x in (4.45, 5.55)$ and the upper wall at $x in (5.0, 6.1)$; both doors are
1.1 m wide. The start is $(5.0, 1.0, 0)$ and the goal is $(5.5, 9.0, 0)$, both
with zero orientation. Collision checking builds the rectangle's world-frame
polygon and tests it against the outer boundary and each wall rectangle; motion
validity samples the SE(2) interpolation at the space's `motion_resolution`
(0.05 in the metric) because the polygon geometry is not checked analytically
along the full motion.

The map was designed with two homotopy classes. The short door route is
unit-length optimal; the longer horizontal bypass is rotation-cheaper under the
weighted objective. This makes the difference between the path-length and
rotation-weighted searches visible in the returned path, not only in a cost
number.

== Cost and estimator

The true cost uses a rotation weight $w = 6$:

$ c(a, b) = sqrt((x_b - x_a)^2 + (y_b - y_a)^2 + (w r Delta theta_"wrap")^2). $

The cheap estimator is the same formula with $hat(w) = 1$, which is exactly the
configuration-space metric:

$ hat(c)(a, b) = sqrt((x_b - x_a)^2 + (y_b - y_a)^2 + (hat(w) r Delta theta_"wrap")^2). $

*Admissibility.* With $0 <= hat(w) <= w$, the angular term satisfies
$(hat(w) r Delta theta)^2 <= (w r Delta theta)^2$, and the translational terms
are identical. Hence $hat(c) <= c$ for every edge. Both expressions are
Euclidean norms in the same coordinates with different positive weights, so
the estimator is also a metric: the unit-weight distance is a valid cost-to-go
lower bound and the triangle inequality applies. The same argument gives
admissibility for the line-46 filter and for $hat(g)$/$hat(h)$. The constructor
rejects an estimator weight larger than the true weight rather than silently
producing an inadmissible bound.

*Implementation.* There is no integral for this objective. The angular
difference is wrapped before squaring, both for the true metric and for the
estimator and its vectorised form. The objective stores the two weights
explicitly (`rotation_weight = 6.0`, `estimator_rotation_weight = 1.0`) and
reports them in its configuration. The path-planning search uses the
unit-weight metric as its heuristic, while complete paths and shortcut
acceptance use the true weighted cost.

== Results

The quality table is `results/frozen/piano_cost_slalom/quality.csv`; the two
cost-over-time plots are `anytime_weighted.png` and `anytime_unit.png` in the
same directory. The notebook intentionally does not produce cost-accounting
tables for this task: the focus is the effect of the objective on the chosen
homotopy class.

#quality-table(
  "figs/tables/piano_slalom_quality.csv",
  ("AORRTC-i", "AORRTC-r", "AORRTC-rs", "AORRTC*", "RRT-Connect"),
  [Quality summary for `slalom` at 10 s and three seeds, true rotation weight 6 and estimator weight 1.  Source: `results/frozen/piano_cost_slalom/quality.csv`.],
) <qpiano>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figs/piano_slalom_anytime_weighted.png", width: 100%),
    image("figs/piano_slalom_anytime_unit.png", width: 100%),
  ),
  caption: [`slalom` cost-over-time curves. Left: true rotation-weighted objective. Right: unit-weight configuration-space path length.  Source: `results/frozen/piano_cost_slalom/`.],
  placement: none,
)

#figure(
  path-grid("figs/piano_slalom_path_", ("aorrtc_i", "aorrtc_r", "aorrtc_rs", "aorrtc_star", "rrt_connect")),
  caption: [`slalom` best paths for all five setups: top row `AORRTC-i`, `AORRTC-r`, `AORRTC-rs`; bottom row `AORRTC*`, `RRT-Connect`.  Full set and GIFs: `results/frozen/piano_cost_slalom/paths/`.],
  placement: none,
)

The table and the path images agree. `AORRTC*` and `AORRTC-rs` reach the
bypass with true costs 11.259 and 11.243, and unit-weight lengths 11.235 and
11.175. The stock `AORRTC-i` reference takes the door route: its unit-weight
length is only 8.302, but its true rotation-weighted cost is 13.364, worse than
both exact-accounting variants despite the shorter geometric path. `RRT-Connect`
ends at 20.979 (best 16.156). The published-accounting `AORRTC-r` has a much
worse median final cost of 16.156,
although one seed reaches 13.336; it is not a clean unit-metric baseline and is
retained mainly to show the gap under rotation costs.

*Conclusion for piano.*
- The rotation weight changes which homotopy class is preferred.
- Correct-accounting `AORRTC*` and `AORRTC-rs` find the bypass. The stock
  path-length `AORRTC-i` stays in the narrow door; it has a shorter unit-metric
  path but a higher true objective cost.
- `AORRTC*` matches `AORRTC-rs` in this three-seed pilot (11.259 vs 11.243) and
  does not need exact integration in the filter.
- The published `AORRTC-r`, which stores the unit-weight estimate, is not
  competitive under the true rotation-weighted cost. It violates a.s.a.o. and
  is only an empirical baseline.
- A plane shortcut must be re-costed: it may reduce unit length while increasing
  the rotation term.

// ===========================================================================
// 5. Panda
// ===========================================================================

= Panda: integrated end-effector cost
<panda>

== Task, scene and state space

The Panda task is the 7-DoF Franka Panda from MotionBenchMaker, scene
`table_pick` at query index 2. The files are
`data/mbm/panda/problems/table_pick_panda/request0002.yaml` and
`scene0002.yaml`; the robot model is the spherized URDF
`data/mbm/panda/panda_spherized.urdf`. The start and goal joint vectors are

#figure(
  table(
    columns: (auto, auto),
    align: (left, left),
    table.header([*Quantity*], [*Joint vector [rad]*]),
    [Start $q_0$], [$[0, -0.785, 0, -2.356, 0, 1.571, 0.785]$],
    [Goal $q_g$], [$[-0.7480, 0.8225, -0.6549, -1.1597, -2.8973, 2.8713, 1.0166]$],
  ),
  caption: [Panda `table_pick` query 2 start and goal.  The values are rounded from the MotionBenchMaker request; the full precision values are used by the code.],
  placement: none,
)

The state is the seven-joint vector $q in R^7$ within the URDF limit box:

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    table.header([*Joint*], [*Lower [rad]*], [*Upper [rad]*]),
    [panda_joint1], [-2.9671], [2.9671],
    [panda_joint2], [-1.8326], [1.8326],
    [panda_joint3], [-2.9671], [2.9671],
    [panda_joint4], [-3.1416], [0.0873],
    [panda_joint5], [-2.9671], [2.9671],
    [panda_joint6], [-0.0873], [3.8223],
    [panda_joint7], [-2.9671], [2.9671],
  ),
  caption: [Panda joint limits from `panda_spherized.urdf`.  All seven joints are revolute; the metric is the Euclidean norm in joint-angle space.],
  placement: none,
)

The metric is Euclidean in joint space. `range = 0.5` therefore means that one
extension changes the joint vector by at most 0.5 in Euclidean norm; an
individual joint can move by at most 0.5 rad when it is the only moving joint.
The robot is represented by collision spheres attached to links of the
spherized URDF. Collision checking transforms those spheres to world coordinates
by forward kinematics and tests each sphere against the scene primitives
(boxes, cylinders and spheres); motion validity samples the joint-space
interpolation at `motion_resolution = 0.06` in the same metric.


The scene contains a table top, four table legs and seven tabletop objects (a
can, a cube and five box-like objects), all as simple primitives; the collision
model uses the spherized Panda, not a mesh-vs-mesh mesh check. The task is a
single query; the notebook does not run the other scenes. The end-effector link
is `panda_link8`, the last link of the arm before the hand. The original
unweighted joint path length is still computed for reference, but it is not the
objective of this experiment.

== Cost and estimator

The true objective is the arc length of the end-effector pose path induced by
the joint-space straight edge. Let $d = b - a$ be the joint displacement. The
geometric Jacobian of the end-effector link is the $6 times 7$ matrix
$J(q) = [J_v(q); J_w(q)]$:

- $J_v(q)$ is the top $3 times 7$ block. It maps joint velocities to the linear
  velocity of the end-effector origin.
- $J_w(q)$ is the bottom $3 times 7$ block. It maps joint velocities to the
  angular velocity of the end-effector.

Along $q(t) = a + t d$, the vectors $J_v(q(t)) d$ and $J_w(q(t)) d$ are the
linear and angular velocity components of the tool for that edge. The objective
is their weighted speed integrated over the edge:

$ c(a, b) = integral_0^1 sqrt(||J_v(q(t)) d||_2^2 + (w ||J_w(q(t)) d||_2)^2) dif t, $

with $w = 2$ m/rad. The weight converts one radian of tool rotation into a
length comparable to translation, so the integral is a length in metres that
measures tool motion rather than joint motion. The cheap estimator is the chord
between the two endpoint poses in the same weighted product metric:

$ hat(c)(a, b) = sqrt(||p_b - p_a||_2^2 + (w theta(R_a, R_b))^2), $

where $p_a, R_a$ is the end-effector pose at $a$, $p_b, R_b$ at $b$, and
$theta(R_a, R_b)$ is the geodesic angle between the two orientations on $"SO"(3)$.

*Admissibility.* Consider the pose path
$gamma(t) = (p(q(t)), R(q(t)))$ in the product metric
$d_P((p_1, R_1), (p_2, R_2)) = sqrt(||p_2-p_1||^2 + (w theta(R_1, R_2))^2)$.
The integrand of $c$ is precisely $||dot(gamma)(t)||$ in this metric, so $c(a,b)$
is the arc length of $gamma$. The chord $d_P(gamma(0), gamma(1))$ is the
shortest distance between the two endpoints, and a curve cannot be shorter
than the distance between its endpoints. Hence $hat(c) <= c$. The same product
metric satisfies the triangle inequality, so for any multi-edge path the sum
of chord lower bounds is at least the chord between the path's endpoints; the
heuristic is admissible too.

*Implementation.* For a state $q$, the URDF is parsed as a serial chain. Each
link transform is obtained by composing its parent transform, the fixed joint
origin and the joint rotation by $q_i$ about its axis; fixed joints contribute
only their origin. This gives the end-effector world pose $(p(q), R(q))$. The
geometric Jacobian $J(q)$ has one column per revolute joint. If joint $i$ has
world-frame axis $z_i(q)$ and origin $o_i(q)$, its column is

$ J_i(q) = (z_i(q) times (p(q) - o_i(q)), z_i(q))^T in R^6. $

The top three entries of each column form $J_v(q)$ and the bottom three form
$J_w(q)$; fixed joints add no column. With 16 Gauss--Legendre nodes and
$q_i = a + t_i d$,

$
  integral_0^1 sqrt(||J_v(q(t)) d||^2 + (w ||J_w(q(t)) d||)^2) dif t
  approx sum_(i=1)^16 omega_i/2
  sqrt(||J_v(q_i) d||^2 + (w ||J_w(q_i) d||)^2).
$

Each exact edge call adds 16 to `integral_evals`. Endpoint poses are cached by
the configuration bytes because the same tree states are queried repeatedly by
candidate filters. The chord uses the relative rotation $R_a^T R_b$ and the clip
of $1/2 ("trace"(R_a^T R_b) - 1)$ to $[-1, 1]$ before the arccosine.

Because the quadrature is a numerical approximation, the implementation returns
$max("quadrature", "endpoint chord")$ as the exact edge cost. This guards the
stored cost against quadrature underestimation and ensures that the cheap filter
can never exceed the stored cost. The integral itself is the intended objective;
the `max` is a conservative numerical safeguard. The objective's heuristic is
the chord, which is a metric lower bound as shown above.

The original unweighted joint path length is *not* an admissible estimator for
this objective. The notebook's diagnostic (`panda_cost_table_pick_cost_functions.png`)
samples 160 random configuration edges and compares the true end-effector cost
with the original joint length and with the endpoint chord. The chord points
lie below the diagonal (estimate ≤ true); the original joint length frequently
lies above it. That is exactly why the cost notebook introduces a separate
admissible estimator rather than reusing the configuration-space metric.

#figure(
  image("figs/panda_table_pick_cost_functions.png", width: 100%),
  caption: [`table_pick` cost-function audit: true end-effector edge cost versus the original unweighted joint path length (left) and versus the endpoint-pose chord estimator (right).  The dashed line is the identity.  The original joint length is not an admissible bound for the end-effector objective; the chord is below the diagonal.  Source: `results/frozen/panda_cost_table_pick_cost_functions.png`.],
  placement: none,
)

== Results

The quality and work tables are in
`results/frozen/panda_cost_table_pick/{quality,total_counts,best_counts}.csv`.
The cost-over-time plots are `anytime_objective.png` and
`anytime_original.png`; the accounting bars are `cost_accounting.png`.

#quality-table(
  "figs/tables/panda_table_pick_quality.csv",
  ("AORRTC-i", "AORRTC-r", "AORRTC-rs", "AORRTC*"),
  [Quality summary for Panda `table_pick` query 2 at 12 s and three seeds, end-effector objective with rotation weight 2.  Source: `results/frozen/panda_cost_table_pick/quality.csv`.],
) <qpanda>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figs/panda_table_pick_anytime_objective.png", width: 100%),
    image("figs/panda_table_pick_anytime_original.png", width: 100%),
  ),
  caption: [Panda `table_pick` cost-over-time curves. Left: true end-effector objective. Right: original unweighted joint path length, shown for reference.  Source: `results/frozen/panda_cost_table_pick/`.],
  placement: none,
)

#counts-table(
  "figs/tables/panda_table_pick_total_counts.csv",
  ("AORRTC-rs", "AORRTC*"),
  [Whole-budget work on Panda, mean over three seeds.  `AORRTC-i` is omitted because its OMPL internal calls are not instrumented and its single event is at the budget end; its three adapter-level true calls are the path queries, not a search-work measurement.  Source: `results/frozen/panda_cost_table_pick/total_counts.csv`.],
) <cpanda>

#figure(
  image("figs/panda_table_pick_cost_accounting.png", width: 85%),
  caption: [`Panda` cost-accounting work for `AORRTC-rs` and `AORRTC*` over the whole budget (mean ± sample std over three seeds). Source: `results/frozen/panda_cost_table_pick/cost_accounting.png`.],
  placement: none,
)

The Panda results separate joint-space length from end-effector cost. The
path-length `AORRTC-i` reference has the shortest median joint path (4.078) but
the highest median end-effector cost (7.066). `AORRTC*` takes a longer joint
path (4.679) and obtains the lowest median end-effector cost (6.087, best
5.168). `AORRTC-r` is close to `AORRTC*` in median cost (6.116, best 5.881) and
in joint length (4.707), while `AORRTC-rs` lands at 7.357 despite correct
accounting. In this pilot, exact accounting with the cheap filter is the
strongest end-effector setup: it is at least as good as `AORRTC-r` in median and
better in the best event, and it avoids the published accounting gap. The close
median of `AORRTC-r` is empirical only; it violates a.s.a.o. by storing
$hat(c)$. The spread over three seeds is visible in the curves; it is not a
statistically resolved ranking.

The work counts qualify the result. `AORRTC*` uses 1,102 true edge calls and
16,011 integral nodes over the budget, compared with 3,004 and 48,069 for
`AORRTC-rs`. The cheap filter makes 67,312 cheap calls. The `AORRTC-i` OMPL
reference shows only three adapter-level true calls and no instrumented cheap
calls; its internal work is not measurable here, and it is not a fair work-count
baseline.

*Conclusion for Panda.*
- Minimising the joint path does not minimise the end-effector cost:
  `AORRTC-i` has the shortest joint path but the worst median end-effector cost
  among the four variants.
- `AORRTC*` has the best median and best-event end-effector cost and chooses a
  longer joint path.
- `AORRTC*` needs far fewer exact evaluations than `AORRTC-rs` over the whole
  budget.
- `AORRTC-r` is close in practice (median 6.116 vs 6.087) but is not a
  theoretically valid a.s.a.o. variant: it stores $hat(c)$. Its result is an
  empirical baseline.
- The original joint length is not an admissible bound for the end-effector
  objective; the cost-function audit shows the chord estimate below the
  diagonal and the joint length often above it.

The frozen Panda result directory contains per-setup path videos
(`paths/<setup>.mp4`), not still path images; the curves and tables above are
the plotted results for this task.

// ===========================================================================
// 6. Reproducibility
// ===========================================================================

= Reproducibility and artifact map
<artifacts>

The experiments are reproducible from the repository.

- Environment: `uv sync --all-extras`; the Python version is pinned in
  `.python-version`. The Panda fetch is `uv run python scripts/fetch_mbm.py`.
- Notebooks: `notebooks/01_moonwalker_cost.ipynb`,
  `notebooks/02_piano_cost.ipynb` and `notebooks/03_panda_cost.ipynb`. The map
  constructors are `notebooks/001_moonwalker_construct.ipynb` and
  `notebooks/002_piano_construct.ipynb`. The build driver is
  `uv run python scripts/build_notebooks.py`.
- Run store: every run is keyed by task, objective, planner, seed, budget,
  parameters and source hash, and stored under `results/runs/` (git-ignored).
  Every accepted path is independently validated by
  `planbench.core.validate.validate_path`.
- Frozen outputs: the curated figures and tables are under `results/frozen/`;
  the one-page summary is `results/frozen/README.md`. The raw runs behind them
  are not committed.

#figure(
  table(
    columns: (1fr, 1.8fr),
    align: (left, left),
    table.header([*Repository path*], [*Contents*]),
    [`results/frozen/moonwalker_cost_mountain/`],
    [`quality.csv`, `total_counts.csv`, `best_counts.csv`, `anytime_terrain.png`, `anytime_planar.png`, `cost_accounting.png`, `paths/`],

    [`results/frozen/moonwalker_cost_serpentine/`], [same structure for `serpentine`],
    [`results/frozen/moonwalker_cost_labyrinth/`], [same structure for `labyrinth`],
    [`results/frozen/piano_cost_slalom/`], [`quality.csv`, `anytime_weighted.png`, `anytime_unit.png`, `paths/`],
    [`results/frozen/panda_cost_table_pick/`],
    [`quality.csv`, `total_counts.csv`, `best_counts.csv`, `anytime_objective.png`, `anytime_original.png`, `cost_accounting.png`, `paths/*.mp4`],

    [`results/frozen/`#linebreak()`panda_cost_table_pick_`#linebreak()`cost_functions.png`],
    [cost-function audit: true cost versus original joint length and versus the endpoint chord],

    [`notebooks/`], [executed notebooks and constructors],
  ),
  caption: [Frozen result locations referenced by this report.  The full per-setup path images and GIFs (Moonwalker, piano) and path videos (Panda) are in each `paths/` directory; this report copies all used media to `report/cost_dmitry/figs/`.],
  placement: none,
)

// ===========================================================================
// References
// ===========================================================================

= References

#set par(justify: false)
#set text(size: 9pt)

[1] T. S. Wilson, W. Thomason, Z. Kingston and J. D. Gammell, "AORRTC:
Almost-Surely Asymptotically Optimal Planning with RRT-Connect," *IEEE Robotics
and Automation Letters*, vol. 10, no. 12, pp. 13375--13382, 2025.
arXiv:2505.10542.

[2] *AORRTC with terrain costs* (course project technical note), 2026.
Repository file `materials/AORRTC_Terrain_Cost_Proposal.pdf`; the algorithm-level
gap, patch and assumptions in @gap are based on this note.

[3] *Improving AORRTC with Relaxed Cost Bounds and Clearance-Aware Planning*
(course project proposal), 2026. Repository file
`materials/AORRTC_Final_Project_Proposal.pdf`; not the main source of the
experiments in this report but the context for the project's Phase-4 axes.

[4] C. Chamzas, A. Quintero, S. Galvan and L. E. Kavraki,
"MotionBenchMaker: A Tool to Generate and Benchmark Motion Planning Datasets,"
*IEEE Robotics and Automation Letters*, vol. 7, no. 2, pp. 882--889, 2022.

[5] `planbench` repository: `README.md`, `docs/experiment-protocol.md`,
`results/frozen/README.md`, and the notebooks in `notebooks/`.
