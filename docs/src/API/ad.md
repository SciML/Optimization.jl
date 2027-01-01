# [Automatic Differentiation Construction Choice Recommendations](@id ad)

The choices for the auto-AD fill-ins with quick descriptions are:

  - `AutoForwardDiff()`: The fastest choice for small optimizations
  - `AutoReverseDiff(compile=false)`: A fast choice for large scalar optimizations
  - `AutoTracker()`: Like ReverseDiff but GPU-compatible
  - `AutoZygote()`: The fastest choice for non-mutating array-based (BLAS) functions
  - `AutoFiniteDiff()`: Finite differencing, not optimal but always applicable
  - `AutoSymbolics()`: The fastest choice for large scalar optimizations
  - `AutoEnzyme()`: Highly performant AD choice for type stable and optimized code
  - `AutoMooncake()`: Like Zygote and ReverseDiff, but supports GPU and mutating code
  - `AutoReactant()`: Compiles the objective with Reactant.jl and differentiates the
    compiled program with Enzyme; runs on any XLA backend (CPU, GPU, TPU). Requires
    the OptimizationReactant sublibrary; first-order derivatives only.

## Automatic Differentiation Choice API

The Auto-AD choices are defined and documented in
[ADTypes.jl](https://docs.sciml.ai/ADTypes/stable/). Optimization.jl accepts
these choices when constructing optimization functions, but does not own their
API.

```@docs
ADTypes.AutoEnzyme
ADTypes.AutoFiniteDiff
ADTypes.AutoForwardDiff
ADTypes.AutoReactant
ADTypes.AutoReverseDiff
ADTypes.AutoTracker
ADTypes.AutoZygote
```

## Writable objective storage with AutoEnzyme

Use [`OptimizationBase.EnzymeWorkspace`](@ref) when the objective writes values
that depend on the decision variables into captured arrays. Give the callable
the signature `f(x, p, workspace)` and put the writable storage in the third
argument. Read-only data can stay in the callable's captures.

```julia
using OptimizationBase: AutoEnzyme, EnzymeWorkspace, OptimizationFunction
using Enzyme, ChainRulesCore

objective = let table = [1.5, 2.5, 3.5]
    EnzymeWorkspace(zeros(1)) do x, index, scratch
        scratch[1] = x[1] - table[index]
        return abs2(scratch[1]) + abs2(x[2])
    end
end
f = OptimizationFunction{true}(objective, AutoEnzyme())
```

The generated in-place `grad` and `fg` create fresh shadows of the declared
workspace and parameters. When they refer to the same mutable object, both
shadows refer to the same shadow object. Pass `nothing` as the workspace for
a read-only callable. An unwrapped callable with an explicit duplicated
annotation still requests a shadow of the entire callable.
With runtime activity, dense parameter arrays with bits element types can
remain passive unless they share storage with the workspace.

Use the default mode or explicitly enable runtime activity with
`Enzyme.set_runtime_activity(Enzyme.Reverse)` if array selection can switch
between writable storage and read-only captures. Calls that share writable
primal storage must synchronize their writes.

```@docs
OptimizationBase.EnzymeWorkspace
```
