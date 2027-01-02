"""
    OptimizationState(;
        iter = 0, u = nothing, objective = nothing, grad = nothing,
        hess = nothing, original = nothing, p = nothing
    )

State passed to an optimization callback at a solver-specific event.

# Fields

- `iter`: solver-provided iteration or callback counter, when available.
  Defaults to `0` when the solver does not supply it.
- `u`: current optimization variables.
- `objective`: current objective value.
- `grad`: current gradient, when available.
- `hess`: current Hessian, when available.
- `original`: solver-specific state object, when available.
- `p`: current optimization parameters.

# Examples

```julia
state = OptimizationState(; iter = 2, u = [1.0], objective = 0.5)
state.iter == 2
```
"""
struct OptimizationState{X, O, G, H, S, P}
    iter::Int
    u::X
    objective::O
    grad::G
    hess::H
    original::S
    p::P
end

function OptimizationState(;
        iter = 0, u = nothing, objective = nothing,
        grad = nothing, hess = nothing, original = nothing, p = nothing
    )
    return OptimizationState(iter, u, objective, grad, hess, original, p)
end
