# [MathOptInterface.jl](@id mathoptinterface)

[MathOptInterface](https://github.com/jump-dev/MathOptInterface.jl) is a Julia
abstraction layer to interface with a variety of mathematical optimization solvers.

## Installation: OptimizationMOI.jl

To use this package, install the OptimizationMOI package:

```julia
import Pkg;
Pkg.add("OptimizationMOI");
```

## Details

The `Optimization` interface to `MathOptInterface` implements the `maxtime` and
`maxiters` common keyword arguments. `maxiters` sets a solver-specific stopping
budget, for the solvers listed below, identified by their `MOI.SolverName`; other
solvers ignore it with a message. For NLopt, the budget is measured in objective
evaluations. Non-integer values are rounded, and positive values are at least 1.
A limit set through the solver's own option, as a keyword argument or in
`OptimizerWithAttributes`, takes precedence over `maxiters`.

`maxiters` applies to one solve. On an optimizer instance such as `Ipopt.Optimizer()`,
it overrides a limit set on the instance for that solve, after which the instance gets
its previous limit back, or the solver's default limit if none was set.

| Solver     | Option set by `maxiters`         |
|:---------- |:-------------------------------- |
| Ipopt      | `max_iter`                       |
| NLopt      | `maxeval`                        |
| Gurobi     | `IterationLimit`                 |
| CPLEX      | `CPX_PARAM_ITLIM`                |
| MOSEK      | `MSK_IPAR_INTPNT_MAX_ITERATIONS` |
| OSQP       | `max_iter`                       |
| ECOS       | `maxit`                          |
| SCS        | `max_iters`                      |
| COSMO      | `max_iter`                       |

The Gurobi and CPLEX options limit only simplex iterations, and the MOSEK option limits
only interior-point iterations. Other algorithms of those solvers, such as the barrier
method of Gurobi and CPLEX, are not limited by `maxiters`; set their limits through the
solver's own options.

`OptimizationMOI` supports an argument `mtkize` which takes a boolean (default to `false`)
that allows automatic symbolic expression generation, this allows using any AD backend with
solvers or interfaces such as AmplNLWriter that require the expression graph of the objective
and constraints. This always happens automatically in the case of the `AutoSymbolics`
`adtype`.

An optimizer which supports the `MathOptInterface` API can be called
directly if no optimizer options have to be defined.

For example, using the [`Ipopt.jl`](https://github.com/jump-dev/Ipopt.jl)
optimizer:

```julia
using OptimizationMOI, Ipopt
sol = solve(prob, Ipopt.Optimizer())
```

The optimizer options are handled in one of two ways. They can either be set via
`OptimizationMOI.MOI.OptimizerWithAttributes()` or as keyword arguments to `solve`.

For example, using the `Ipopt.jl` optimizer:

```julia
using OptimizationMOI, Ipopt
opt = OptimizationMOI.MOI.OptimizerWithAttributes(Ipopt.Optimizer,
    "option_name" => option_value, ...)
sol = solve(prob, opt)

sol = solve(prob, Ipopt.Optimizer(); option_name = option_value, ...)
```

## Multipliers and warm starts

For MOI solvers, `get_dual(sol)` returns a snapshot of the dual solution with
`constraints` (problem constraint multipliers in constraint order), `lower` and
`upper` (variable-bound multipliers in variable order), and `reduced_costs`
(`lower + upper`). Bound multipliers are zero where no bound exists, and an
unavailable result is `nothing`. Dual fields are also `nothing` unless MOI reports
`DualStatus` as `FEASIBLE_POINT` or `NEARLY_FEASIBLE_POINT`. Values use MOI's dual
sign convention.
`get_dual(sol, i)` returns the multiplier of the `i`th problem constraint.
ModelingToolkit systems may canonicalize constraint expressions, so multiplier
signs follow the canonicalized rows rather than the original equation's left side.

To warm start, pass the snapshot, or a named tuple with any of `constraints`,
`lower`, and `upper`, as `dual_values` to `init`, `solve`, or
`OptimizationBase.reinit!`. Entries for absent variable bounds are ignored. The
solver must support the corresponding MOI start attributes, otherwise solving
raises an error, and it may need its own options to use them, such as Ipopt's
`warm_start_init_point`. For example, minimize `(x - p)^2` subject to `x ≤ 1`,
then re-solve from the previous primal and dual solution:

```@example IpoptWarmStart
using OptimizationBase, OptimizationMOI, Ipopt, ADTypes, ForwardDiff

cons!(res, x, p) = (res[1] = x[1]; nothing)
f = OptimizationFunction((x, p) -> (x[1] - p[1])^2, ADTypes.AutoForwardDiff(); cons = cons!)
prob = OptimizationProblem(f, [0.5], [2.0];
    lb = [0.0], ub = [3.0], lcons = [-Inf], ucons = [1.0])

cache = init(prob, Ipopt.Optimizer(); print_level = 0, warm_start_init_point = "yes")
sol = solve!(cache)
OptimizationBase.reinit!(cache; u0 = sol.u, dual_values = get_dual(sol))
sol2 = solve!(cache)
(; x = round(sol2.u[1]; digits = 4), constraint_dual = round(get_dual(sol2, 1); digits = 4))
```

The solution is `x ≈ 1` with a constraint multiplier of approximately `-2` in
MOI's sign convention.

HiGHS returns multipliers for affine and quadratic problems but does not support
MOI constraint dual starts, so warm start it with `u0` only. This example
minimizes `p[1] * x + 5` subject to `x + p[2] ≥ 3` and re-solves after changing
the parameters:

```@example HiGHSLinearWarmStart
using OptimizationBase, OptimizationMOI, HiGHS, ADTypes

cons!(res, x, p) = (res[1] = x[1] + p[2]; nothing)
f = OptimizationFunction((x, p) -> p[1] * x[1] + 5, ADTypes.AutoSymbolics(); cons = cons!)
prob = OptimizationProblem(f, [1.0], [2.0, 1.0];
    lb = [0.0], ub = [5.0], lcons = [3.0], ucons = [Inf])
cache = init(prob, HiGHS.Optimizer(); output_flag = false)
sol = solve!(cache)
OptimizationBase.reinit!(cache; u0 = sol.u, p = [3.0, 0.0])
sol2 = solve!(cache)
(; first_dual = round(get_dual(sol, 1); digits = 4), x = round(sol2.u[1]; digits = 4),
    second_dual = round(get_dual(sol2, 1); digits = 4))
```

The multipliers are approximately `2` and `3`, respectively, and the second
solution has `x ≈ 3`.

`get_dual` snapshots remain valid when the cache or optimizer is reused, but
`sol.original` may be emptied when an optimizer instance is reused. Changing `p`
with `reinit!` is supported for affine and quadratic problems, whose expressions
are re-evaluated on every solve. An NLP cache has a fixed problem size, so
`reinit!` rejects a `u0` with a different number of variables. An affine or
quadratic cache may change the variable count when `lb`, `ub`, and `int` are
absent or already match the new length; otherwise `reinit!` rejects the update.
Incoming or retained bound starts must match the resulting variable count, or
`dual_values = nothing` must clear them. Ipopt may not compute fixed-variable
bound multipliers with its default `fixed_variable_treatment`; consult its
options when those multipliers are needed.

```@autodocs
Modules = [OptimizationMOI]
Private = false
```

## Optimizers

#### Ipopt.jl (MathOptInterface)

  - [`Ipopt.Optimizer`](https://github.com/jump-dev/Ipopt.jl)
  - The full list of optimizer options can be found in the [Ipopt Documentation](https://coin-or.github.io/Ipopt/OPTIONS.html#OPTIONS_REF)

#### KNITRO.jl (MathOptInterface)

  - [`KNITRO.Optimizer`](https://github.com/jump-dev/KNITRO.jl)
  - The full list of optimizer options can be found in the [KNITRO Documentation](https://www.artelys.com/app/docs/knitro/3_referenceManual/callableLibraryAPI.html)

#### Juniper.jl (MathOptInterface)

  - [`Juniper.Optimizer`](https://github.com/lanl-ansi/Juniper.jl)
  - Juniper requires a nonlinear optimizer to be set via the `nl_solver` option,
    which must be a MathOptInterface-based optimizer. See the
    [Juniper documentation](https://github.com/lanl-ansi/Juniper.jl) for more
    detail.

```@example MOI
using OptimizationBase, OptimizationMOI, Juniper, Ipopt, ADTypes, ForwardDiff
rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
x0 = zeros(2)
_p = [1.0, 100.0]

f = OptimizationFunction(rosenbrock, ADTypes.AutoForwardDiff())
prob = OptimizationProblem(f, x0, _p)

opt = OptimizationMOI.MOI.OptimizerWithAttributes(
    Juniper.Optimizer,
    "nl_solver" => OptimizationMOI.MOI.OptimizerWithAttributes(
        Ipopt.Optimizer,
        "print_level" => 0
    )
)
sol = solve(prob, opt)
```

#### Using Integer Constraints

The following shows how to use integer linear programming within `Optimization`. We will solve the classical Knapsack Problem using `Juniper.jl`.

  - [`Juniper.Optimizer`](https://github.com/lanl-ansi/Juniper.jl)

  - Juniper requires a nonlinear optimizer to be set via the `nl_solver` option,
    which must be a MathOptInterface-based optimizer. See the
    [Juniper documentation](https://github.com/lanl-ansi/Juniper.jl) for more
    detail.
  - The integer domain is inferred based on the bounds of the variable:

      + Setting the lower bound to zero and the upper bound to one corresponds to `MOI.ZeroOne()` or a binary decision variable
      + Providing other or no bounds corresponds to `MOI.Integer()`

```@example MOI
v = [1.0, 2.0, 4.0, 3.0]
w = [5.0, 4.0, 3.0, 2.0]
W = 4.0
u0 = [0.0, 0.0, 0.0, 1.0]

optfun = OptimizationFunction(
    (u, p) -> -v'u, cons = (res, u, p) -> res .= w'u,
    ADTypes.AutoForwardDiff()
)

optprob = OptimizationProblem(
    optfun, u0; lb = zero.(u0), ub = one.(u0),
    int = ones(Bool, length(u0)),
    lcons = [-Inf;], ucons = [W;]
)

nl_solver = OptimizationMOI.MOI.OptimizerWithAttributes(
    Ipopt.Optimizer,
    "print_level" => 0
)
minlp_solver = OptimizationMOI.MOI.OptimizerWithAttributes(
    Juniper.Optimizer,
    "nl_solver" => nl_solver
)

res = solve(optprob, minlp_solver)
```
