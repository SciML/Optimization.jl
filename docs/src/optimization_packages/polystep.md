# [PolyStep.jl](@id polystep)

[PolyStep.jl](https://github.com/anindex/PolyStep.jl) is a gradient-free optimizer for piecewise-constant and black-box objectives.

## Installation: PolyStep.jl

The Optimization.jl integration is a package extension in PolyStep.jl, so no separate Optimization solver package is needed. Install PolyStep together with the interface package:

```julia
import Pkg;
Pkg.add(["OptimizationBase", "PolyStep"]);
```

`Optimization` can be used instead of `OptimizationBase`; both provide the same interface.

For the algorithm, solver options, and a worked example, see the
[Optimization.jl section of the PolyStep.jl guide](https://anindex.github.io/PolyStep.jl/stable/guide/#Optimization.jl).
