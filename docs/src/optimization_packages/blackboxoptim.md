# BlackBoxOptim.jl

[`BlackBoxOptim`](https://github.com/SciML/BlackBoxOptim.jl) is a Julia package implementing **(Meta-)heuristic/stochastic algorithms** that do not require differentiability.

## Installation: OptimizationBBO.jl

To use this package, install the OptimizationBBO package:

```julia
import Pkg;
Pkg.add("OptimizationBBO");
```

## Global Optimizers

### Without Constraint Equations

The algorithms in [`BlackBoxOptim`](https://github.com/SciML/BlackBoxOptim.jl) are performing global optimization on problems without
constraint equations. However, lower and upper constraints set by `lb` and `ub` in the `OptimizationProblem` are required.

A `BlackBoxOptim` algorithm is called by `BBO_` prefix followed by the algorithm name:

  - Natural Evolution Strategies:
    
      + Separable NES: `BBO_separable_nes()`
      + Exponential NES: `BBO_xnes()`
      + Distance-weighted Exponential NES: `BBO_dxnes()`

  - Differential Evolution optimizers, 5 different:
    
      + Adaptive DE/rand/1/bin: `BBO_adaptive_de_rand_1_bin()`
      + Adaptive DE/rand/1/bin with radius limited sampling: `BBO_adaptive_de_rand_1_bin_radiuslimited()`
      + DE/rand/1/bin: `BBO_de_rand_1_bin()`
      + DE/rand/1/bin with radius limited sampling (a type of trivial geography): `BBO_de_rand_1_bin_radiuslimited()`
      + DE/rand/2/bin: `de_rand_2_bin()`
      + DE/rand/2/bin with radius limited sampling (a type of trivial geography): `BBO_de_rand_2_bin_radiuslimited()`
  - Direct search:
    
      + Generating set search:
        
          * Compass/coordinate search: `BBO_generating_set_search()`
          * Direct search through probabilistic descent: `BBO_probabilistic_descent()`
  - Resampling Memetic Searchers:
    
      + Resampling Memetic Search (RS): `BBO_resampling_memetic_search()`
      + Resampling Inheritance Memetic Search (RIS): `BBO_resampling_inheritance_memetic_search()`
  - Stochastic Approximation:
    
      + Simultaneous Perturbation Stochastic Approximation (SPSA): `BBO_simultaneous_perturbation_stochastic_approximation()`
  - RandomSearch (to compare to): `BBO_random_search()`

The recommended optimizer is `BBO_adaptive_de_rand_1_bin_radiuslimited()`

The currently available algorithms are listed [here](https://github.com/SciML/BlackBoxOptim.jl#state-of-the-library)

```@docs
OptimizationBBO.BBO_separable_nes
OptimizationBBO.BBO_xnes
OptimizationBBO.BBO_dxnes
OptimizationBBO.BBO_adaptive_de_rand_1_bin
OptimizationBBO.BBO_adaptive_de_rand_1_bin_radiuslimited
OptimizationBBO.BBO_de_rand_1_bin
OptimizationBBO.BBO_de_rand_1_bin_radiuslimited
OptimizationBBO.BBO_de_rand_2_bin
OptimizationBBO.BBO_de_rand_2_bin_radiuslimited
OptimizationBBO.BBO_generating_set_search
OptimizationBBO.BBO_probabilistic_descent
OptimizationBBO.BBO_resampling_memetic_search
OptimizationBBO.BBO_resampling_inheritance_memetic_search
OptimizationBBO.BBO_simultaneous_perturbation_stochastic_approximation
OptimizationBBO.BBO_random_search
OptimizationBBO.BBO_borg_moea
```

## Example

The Rosenbrock function can be optimized using the `BBO_adaptive_de_rand_1_bin_radiuslimited()` as follows:

```@example BBO
using OptimizationBase, OptimizationBBO
rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
x0 = zeros(2)
p = [1.0, 100.0]
f = OptimizationFunction(rosenbrock)
prob = OptimizationProblem(f, x0, p, lb = [-1.0, -1.0], ub = [1.0, 1.0])
sol = solve(
    prob, BBO_adaptive_de_rand_1_bin_radiuslimited(),
    maxiters = 100000, maxtime = 1000.0
)
```

## Multi-objective Optimization

For multi-objective problems, wrap an objective function returning a tuple of objective
values `(f1, f2, ...)` in a [`MultiObjectiveOptimizationFunction`](@ref multiobjfunction)
and solve with `BBO_borg_moea()`.

`OptimizationBBO` does not re-export `BlackBoxOptim`. Import `ParetoFitnessScheme`
explicitly from `BlackBoxOptim` (rather than `using BlackBoxOptim`, which also exports
`OptimizationProblem` and conflicts with `OptimizationBase.OptimizationProblem`):

```@example BBO-MOO
using OptimizationBase, OptimizationBBO
using BlackBoxOptim: ParetoFitnessScheme
using Random

Random.seed!(1234)

function zdt1(x, p)
    f1 = x[1]
    g = 1 + 9 * sum(x[2:end]) / (length(x) - 1)
    f2 = g * (1 - sqrt(f1 / g))
    return (f1, f2)
end

mof = MultiObjectiveOptimizationFunction(zdt1)
prob = OptimizationProblem(mof, [0.25, 0.25]; lb = [0.0, 0.0], ub = [1.0, 1.0])
sol = solve(
    prob, BBO_borg_moea();
    NumDimensions = 2,
    FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
    maxiters = 5000
)
```

Pass both `NumDimensions` and `FitnessScheme = ParetoFitnessScheme{N}(is_minimizing = true)`
as keyword arguments to `solve`, where `N` is the number of objectives. The returned
solution stores a single candidate vector in `sol.u` and its objective tuple in
`sol.objective`, while `sol.original` holds the underlying `BlackBoxOptim` result.

Solver metadata covers the single-objective BlackBoxOptim methods. The multi-objective `BBO_borg_moea()` wrapper has no metadata entry.
