# [PolyStep.jl](@id polystep)

[PolyStep.jl](https://github.com/anindex/PolyStep.jl) is a gradient-free optimizer for piecewise-constant and black-box objectives, such as losses that involve an `argmax`, a combinatorial solver, or an integer-valued simulation. Each step evaluates the vertices of a randomly rotated polytope and moves to a weighted average of them, so it can cross flat regions where a gradient is zero or unavailable.

## Installation: PolyStep.jl

The Optimization.jl integration is a package extension in PolyStep.jl, so no separate Optimization solver package is needed. Install PolyStep together with the interface package:

```julia
import Pkg;
Pkg.add(["OptimizationBase", "PolyStep"]);
```

`Optimization` can be used instead of `OptimizationBase`; both provide the same interface used here.

## Algorithm

The algorithm is called by `PolyStepOptimizer`. It supports box constraints set by `lb` and `ub`, `MaxSense`, `maxiters`, `maxtime`, and callbacks. Nonlinear constraints are not supported.

PolyStep evaluates a batch of candidate points in every round. Passing the `batched` keyword to `solve` evaluates all of those candidates in one call. Without it, the scalar objective is evaluated once per candidate. The complete solver API is documented in the [PolyStep.jl documentation](https://anindex.github.io/PolyStep.jl/stable/).

## Example

This piecewise-constant objective is zero whenever every coordinate is smaller than one in absolute value. Its gradient is zero almost everywhere, but PolyStep can minimize it with batched evaluations:

```@example PolyStep
using OptimizationBase, PolyStep, Random

f(u, p) = sum(floor.(abs.(u)))
prob = OptimizationProblem(f, fill(5.5, 10))

sol = solve(
    prob,
    PolyStepOptimizer(epsilon = 0.1, step_radius = 1.0);
    maxiters = 100,
    batched = X -> vec(sum(floor.(abs.(X)); dims = 1)),
    rng = Xoshiro(0),
)

(sol.objective, sol.retcode)
```
