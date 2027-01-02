"""
    OptimizationState(;
        iter = 0, u = nothing, objective = nothing, grad = nothing,
        hess = nothing, original = nothing, p = nothing
    )

State passed to an optimization callback after a solver step.

# Fields

- `iter`: current iteration.
- `u`: current optimization variables.
- `objective`: current objective value.
- `grad`: current gradient, when available.
- `hess`: current Hessian, when available.
- `original`: solver-specific state object, when available.
- `p`: current optimization parameters.

`objective`, `grad` and `hess` are always those of the objective as written, also under
`MaxSense` for solvers that minimize its negation; `original` is left as the solver
reports it.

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

# Under MaxSense a solver without native sense support minimizes -f (apply_sense); this gives
# the callback the user's sign back, as build_solution does for the final objective (#858).
struct SenseRestoredCallback{C}
    callback::C
end

_negate(::Nothing) = nothing
_negate(x) = -x    # a copy: `grad` and `hess` may be the solver's own buffers

restore_sense(s::OptimizationState) = OptimizationState(
    s.iter, s.u, _negate(s.objective), _negate(s.grad), _negate(s.hess), s.original, s.p
)
restore_sense(state) = state    # e.g. OptimizationODE passes `u`

(c::SenseRestoredCallback)(state, loss, args...) = c.callback(restore_sense(state), -loss, args...)
(c::SenseRestoredCallback)(state) = c.callback(restore_sense(state))

sense_restored_callback(callback) = SenseRestoredCallback(callback)
sense_restored_callback(callback::Union{NullCallback, Nothing}) = callback
