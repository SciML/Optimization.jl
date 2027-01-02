# [OptimizationFunction](@id optfunction)

```@docs
SciMLBase.OptimizationFunction
OptimizationBase.instantiate_function
OptimizationBase.instantiate_rebuildable
OptimizationBase.reinit_and_rebuild!
OptimizationBase.lag_hess_structure
```

## [MultiObjectiveOptimizationFunction](@id multiobjfunction)

`SciMLBase.MultiObjectiveOptimizationFunction` is defined by
[SciMLBase](https://github.com/SciML/SciMLBase.jl) and re-exported by `Optimization` and
`OptimizationBase`. It represents a vector-valued objective `f(u, p)` for multi-objective
optimization.

### Constructor

```julia
MultiObjectiveOptimizationFunction(f, args...; kwargs...)
MultiObjectiveOptimizationFunction{iip}(
    f, adtype::AbstractADType = NoAD();
    jac = nothing,
    hess = Vector{Nothing}(undef, 0),
    hv = nothing,
    cons = nothing,
    cons_j = nothing,
    cons_jvp = nothing,
    cons_vjp = nothing,
    cons_h = nothing,
    hess_prototype = nothing,
    cons_jac_prototype = nothing,
    cons_hess_prototype = nothing,
    observed = SciMLBase.DEFAULT_OBSERVED_NO_TIME,
    expr = nothing,
    cons_expr = nothing,
    sys = nothing,
    lag_h = nothing,
    lag_hess_prototype = nothing,
    hess_colorvec = nothing,
    cons_jac_colorvec = nothing,
    cons_hess_colorvec = nothing,
    lag_hess_colorvec = nothing,
    initialization_data = nothing,
)
```

When `f` already defines `jac_prototype`, `observed`, `sys`, `colorvec`, or
`initialization_data`, the `{iip}` constructor forwards those values to
`cons_jac_prototype`, `observed`, `sys`, `hess_colorvec`, `cons_jac_colorvec`,
`cons_hess_colorvec`, and `initialization_data`, respectively.

The outer constructor checks `isinplace(f, 3)` and delegates to
`MultiObjectiveOptimizationFunction{true}(f, args...; kwargs...)`. The `{iip}`
constructor checks `isinplace(f, 2; has_two_dispatches = false, isoptimization = true)`.
In Optimization.jl, `OptimizationBase.instantiate_function` defines `NoAD()` methods for
`MultiObjectiveOptimizationFunction`, and `OptimizationBase.apply_sense` returns the
function unchanged (so `MaxSense` is not automatically negated).

### Fields

`MultiObjectiveOptimizationFunction` mirrors `OptimizationFunction`, except that `jac`
replaces the scalar `grad` field and `fg`/`fgh` are absent:

  - Objective and AD: `f`, `adtype`
  - Objective derivatives: `jac`, `hess`, `hv`
  - Constraints and constraint derivatives: `cons`, `cons_j`, `cons_jvp`, `cons_vjp`, `cons_h`
  - Prototypes and Lagrangian Hessian: `hess_prototype`, `cons_jac_prototype`, `cons_hess_prototype`, `lag_h`, `lag_hess_prototype`
  - Color vectors: `hess_colorvec`, `cons_jac_colorvec`, `cons_hess_colorvec`, `lag_hess_colorvec`
  - Symbolic and metadata fields: `observed`, `expr`, `cons_expr`, `sys`, `initialization_data`

### Objective Return Conventions by Backend

Each multi-objective backend expects a different return value from `f(u, p)`:

| Backend | Objective return `f(u, p)` | Bounds (`lb`, `ub`) | Returned `sol.u` / `sol.objective` | Notes |
| --- | --- | --- | --- | --- |
| [`OptimizationBBO`](../optimization_packages/blackboxoptim.md) (`BBO_borg_moea()`) | Tuple of objectives, `(f1, f2, ...)` | Required | `sol.u` is a single candidate vector; `sol.objective` is its objective tuple | Pass `NumDimensions` and `FitnessScheme = ParetoFitnessScheme{N}(is_minimizing = true)` (imported from `BlackBoxOptim`). In callbacks, `state.objective` and the second argument are the raw objective tuple unwrapped from `BlackBoxOptim.IndexedTupleFitness`. |
| [`OptimizationEvolutionary`](@ref evolutionary) (`Evolutionary.NSGA2()`) | Vector of objectives, `[f1, f2, ...]` | Optional | `sol.u` is a vector of candidate vectors; `sol.objective` is `f(sol.u[1], p)` | When `lb` and `ub` are provided, `u0` is not used and the initial population is sampled within the bounds. When omitted, `u0` and `f(u0, p)` are passed to `Evolutionary.optimize`. |
| [`OptimizationMetaheuristics`](@ref metaheuristics) (`NSGA2`, `NSGA3`, `SPEA2`, `CCMO`, `MOEAD_DE`, `SMS_EMOA`) | 3-tuple `(F, g, h)` of objective vector, inequality constraints `g(u) <= 0`, and equality constraints `h(u) = 0` | Required | From `Metaheuristics.minimizer(opt_res)` and `Metaheuristics.minimum(opt_res)` | Return empty vectors (`Float64[], Float64[]`) or `[0.0], [0.0]` when unconstrained. Any `cons` callback constraints on the problem are appended to `g` and `h`. |
