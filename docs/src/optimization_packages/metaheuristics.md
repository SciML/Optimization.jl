# [Metaheuristics.jl](@id metaheuristics)

[`Metaheuristics`](https://github.com/jmejia8/Metaheuristics.jl) is a Julia package implementing **metaheuristic algorithms** for global optimization that does not require for the optimized function to be differentiable.

## Installation: OptimizationMetaheuristics.jl

To use this package, install the OptimizationMetaheuristics package:

```julia
import Pkg;
Pkg.add("OptimizationMetaheuristics");
```

## Global Optimizer

### Without Constraint Equations

A `Metaheuristics` Single-Objective algorithm is called using one of the following:

  - Evolutionary Centers Algorithm: `ECA()`

  - Differential Evolution: `DE()` with 5 different strategies
    
      + `DE(strategy=:rand1)` - default strategy
      + `DE(strategy=:rand2)`
      + `DE(strategy=:best1)`
      + `DE(strategy=:best2)`
      + `DE(strategy=:randToBest1)`
  - Particle Swarm Optimization: `PSO()`
  - Artificial Bee Colony: `ABC()`
  - Gravitational Search Algorithm: `CGSA()`
  - Simulated Annealing: `SA()`
  - Whale Optimization Algorithm: `WOA()`

Each optimizer sets default settings based on the optimization problem, but specific parameters can be set as shown in the original [`Documentation`](https://jmejia8.github.io/Metaheuristics.jl/stable/algorithms/)

Additionally, `Metaheuristics` common settings which would be defined by [`Metaheuristics.Options`](https://jmejia8.github.io/Metaheuristics.jl/stable/api/#Metaheuristics.Options) can be simply passed as special keyword arguments to `solve` without the need to use the `Metaheuristics.Options` struct.

Lastly, information about the optimization problem such as the true optimum is set via [`Metaheuristics.Information`](https://jmejia8.github.io/Metaheuristics.jl/stable/api/#Metaheuristics.Information) and passed as part of the optimizer struct to `solve` e.g., `solve(prob, ECA(information = Metaheuristics.Information(f_optimum = 0.0)))`

The currently available algorithms and their parameters are listed [here](https://jmejia8.github.io/Metaheuristics.jl/stable/algorithms/).

## Reexported Metaheuristics.jl API

`using OptimizationMetaheuristics` brings Metaheuristics.jl's algorithm names into
scope, so that `solve(prob, ECA())` works without a separate `using Metaheuristics`.
These names are owned and documented by
[Metaheuristics.jl](https://jmejia8.github.io/Metaheuristics.jl/stable/algorithms/);
this package only re-exports them.

  - Single objective: `ECA`, `DE`, `PSO`, `ABC`, `CGSA`, `SA`, `WOA`, `GA`, `SHADE`,
    `RDEx`, `εDE`, `MCCGA`, `BRKGA`, `CSO`, `GRASP`, `VND`, `VNS`
  - Multi objective and constrained: `NSGA2`, `NSGA3`, `SMS_EMOA`, `SPEA2`, `MOEAD_DE`,
    `CCMO`
  - The `Metaheuristics` module itself

Metaheuristics' configuration objects keep the qualified spelling the examples above
use — `Metaheuristics.Options`, `Metaheuristics.Information` — because `Options` is far
too generic a name to put into every namespace. Its own `Metaheuristics.optimize` driver
and its multi-criteria decision-making surface are not re-exported either.

!!! note
    
    `DE`, `GA` and `NSGA2` are also exported by
    [Evolutionary.jl](@ref evolutionary). If you load both
    `OptimizationMetaheuristics` and `OptimizationEvolutionary`, qualify those three.

Anything else from Metaheuristics.jl must be imported from Metaheuristics directly.

## Notes

The algorithms in [`Metaheuristics`](https://github.com/jmejia8/Metaheuristics.jl) perform global optimization. Lower and upper bounds set by
`lb` and `ub` in the `OptimizationProblem` are required. Constraint equations are supported by the algorithms listed below.

## Examples

The Rosenbrock function can be optimized using the Evolutionary Centers Algorithm `ECA()` as follows:

```@example Metaheuristics
using OptimizationBase, OptimizationMetaheuristics
rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
x0 = zeros(2)
p = [1.0, 100.0]
f = OptimizationFunction(rosenbrock)
prob = OptimizationProblem(f, x0, p, lb = [-1.0, -1.0], ub = [1.0, 1.0])
sol = solve(prob, ECA(), maxiters = 100000, maxtime = 1000.0)
```

Per default `Metaheuristics` ignores the initial values `x0` set in the `OptimizationProblem`. In order to for `Optimization` to use `x0` we have to set `use_initial=true`:

```@example Metaheuristics
sol = solve(prob, ECA(), use_initial = true, maxiters = 100000, maxtime = 1000.0)
```

### With Constraint Equations

Constraints `lcons ≤ cons(x) ≤ ucons` are passed to the algorithms that support constraints
according to the algorithm table of the Metaheuristics.jl documentation: `ECA`, `DE`, `PSO`,
`SA`, `GA` (including `BRKGA`), `SHADE`, `εDE` and `CSO`, as well as the multi-objective
`NSGA2`, `NSGA3`, `SMS_EMOA`, `SPEA2` and `CCMO`. A constraint with `lcons[i] == ucons[i]` is
an equality constraint, and every finite bound of the other constraints is an inequality
constraint. The algorithms prefer solutions with a lower sum of constraint violations and compare
the objective of solutions with equal violation sums. Equality constraints are considered
satisfied within the tolerance `h_tol` of `Metaheuristics.Options`, which defaults to zero.

```@example Metaheuristics
cons(res, x, p) = (res .= [x[1]^2 + x[2]^2])
f = OptimizationFunction(rosenbrock; cons)
prob = OptimizationProblem(f, x0, p, lb = [-1.0, -1.0], ub = [1.0, 1.0],
    lcons = [-Inf], ucons = [0.5])
sol = solve(prob, DE())
```

For a multi-objective function, which returns the objective values together with its own
constraint values `(F, g, h)`, the constraints given by `cons` are appended to `g` and `h`.

## Multi-objective optimization

The ZDT1 example returns two objective values and empty vectors for the inequality
and equality constraints.

```@example MOO-Metaheuristics
using OptimizationBase
using OptimizationMetaheuristics: Metaheuristics
using Statistics: mean

function zdt1(x)
    f1 = x[1]
    g = 1 + 9 * mean(x[2:end])
    f2 = g * (1 - sqrt(f1 / g))
    return [f1, f2], Float64[], Float64[]
end

objective = MultiObjectiveOptimizationFunction((x, p) -> zdt1(x))
prob = OptimizationProblem(objective, fill(0.5, 3); lb = zeros(3), ub = ones(3))

weights = Metaheuristics.gen_ref_dirs(2, 100)
sol1 = solve(prob, Metaheuristics.NSGA2(); maxiters = 100, use_initial = true)
sol2 = solve(prob, Metaheuristics.NSGA3(); maxiters = 100, use_initial = true)
sol3 = solve(prob, Metaheuristics.SPEA2(); maxiters = 100, use_initial = true)
sol4 = solve(prob, Metaheuristics.CCMO(Metaheuristics.NSGA2(N = 100, p_m = 0.001)); maxiters = 100)
sol5 = solve(prob, Metaheuristics.MOEAD_DE(weights); maxiters = 100, use_initial = true)
sol6 = solve(prob, Metaheuristics.SMS_EMOA(); maxiters = 100, use_initial = true)
```
